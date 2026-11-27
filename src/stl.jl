using Markdown
using InteractiveUtils

using Zygote

struct Trace{X, T}
	x::X
	t::T
end

begin
	¬ = ! # \neg
	∧(a,b) = a && b # \wedge
	∨(a,b) = a || b # \vee
	⟹(p,q) = ¬p ∨ q	# \implies
	⟺(p,q) = (p ⟹ q) ∧ (q ⟹ p)	# \iff
end;

abstract type Formula end

const IndexInterval = AbstractUnitRange{<:Integer}   # contiguous sample indices, 1 = now
const TimeInterval  = Tuple{Real, Real}               # (a, b) in time units, for a Trace
const Interval      = Union{IndexInterval, TimeInterval, Missing}

begin
	∧(ϕ1::Formula, ϕ2::Formula) = xᵢ->ϕ1(xᵢ) ∧ ϕ2(xᵢ)
	∨(ϕ1::Formula, ϕ2::Formula) = xᵢ->ϕ1(xᵢ) ∨ ϕ2(xᵢ)
end

Base.map(ϕ::Formula, x::AbstractArray) = map(t->ϕ(x[t:end]), eachindex(x))

begin
	Base.@kwdef struct Atomic <: Formula
		value::Bool
		ρ_bound = value ? Inf : -Inf
	end

	(ϕ::Atomic)(x) = ϕ.value
	ρ(xₜ, ϕ::Atomic) = ϕ.ρ_bound
	ρ̃(xₜ, ϕ::Atomic, w=W) = ρ(xₜ, ϕ)
end


begin
	Base.@kwdef struct AtomicFunction <: Formula
		f::Function # ℝⁿ → 𝔹
		ρ_max = Inf
	end

	(ϕ::AtomicFunction)(x) = map(xₜ->all(xₜ), ϕ.f(x))
	ρ(xₜ, ϕ::AtomicFunction) = xₜ ? ϕ.ρ_max : -ϕ.ρ_max
	ρ̃(xₜ, ϕ::AtomicFunction, w=W) = ρ(xₜ, ϕ)
end


# An STL predicate is μ(x) > c (or < c) with μ: ℝⁿ → ℝ and a scalar threshold c.
scalar_threshold(c::Real) = c
scalar_threshold(c) = throw(ArgumentError("an STL predicate needs a scalar threshold, got $c; \
	for several components write a conjunction, e.g. (x -> x[1] > 0) ∧ (x -> x[2] > 0)"))

begin
	struct Predicate{F, C<:Real} <: Formula
		μ::F # ℝⁿ → ℝ
		c::C # scalar threshold
		Predicate(μ::F, c) where {F} = (t = scalar_threshold(c); new{F, typeof(t)}(μ, t))
	end

	(ϕ::Predicate)(x::Union{Real, AbstractVector}) = map(xₜ->all(xₜ .> ϕ.c), ϕ.μ(x))
	ρ(x::Union{Real, AbstractVector}, ϕ::Predicate) = map(xₜ->xₜ - ϕ.c, ϕ.μ(x))
	
	(ϕ::Predicate)(x::AbstractMatrix) = ϕ.μ(x[:, 1]) > ϕ.c
	ρ(x::AbstractMatrix, ϕ::Predicate) = ϕ.μ(x[:, 1]) - ϕ.c
	ρ̃(x, ϕ::Predicate, w=W) = ρ(x, ϕ)

    ρ(x, ϕ::Predicate, ::Colon) = map(col -> ϕ.μ(col) - ϕ.c, eachcol(x))
    ρ(x::Trace, ϕ::Predicate, ::Colon) = ρ(x.x, ϕ, :)
	ρ̃_vec(x, ϕ::Predicate, w=W) = ρ_vec(x, ϕ, :)
end

begin
	struct FlippedPredicate{F<:Function, C<:Real} <: Formula
		μ::F#Function # ℝⁿ → ℝ
		c::C # scalar threshold
		FlippedPredicate(μ::F, c) where {F<:Function} = (t = scalar_threshold(c); new{F, typeof(t)}(μ, t))
	end

	(ϕ::FlippedPredicate)(x::Union{Real, AbstractVector}) = map(xₜ->all(xₜ .< ϕ.c), ϕ.μ(x))
	ρ(x::Union{Real, AbstractVector}, ϕ::FlippedPredicate) = map(xₜ->ϕ.c - xₜ, ϕ.μ(x))
    
	(ϕ::FlippedPredicate)(x::AbstractMatrix) = ϕ.μ(x[:, 1]) < ϕ.c
	ρ(x::AbstractMatrix, ϕ::FlippedPredicate) = -(ϕ.μ(x[:, 1]) - ϕ.c)
	ρ̃(x::AbstractMatrix, ϕ::FlippedPredicate, w=W) = ρ(x, ϕ)

	ρ(x, ϕ::FlippedPredicate, ::Colon) = map(col -> -(ϕ.μ(col) - ϕ.c), eachcol(x))
	ρ(x::Trace, ϕ::FlippedPredicate, ::Colon) = ρ(x.x, ϕ, :)
    ρ̃_vec(x, ϕ::FlippedPredicate, w=W) = ρ_vec(x, ϕ, :)
end

(ϕ::Union{Predicate, FlippedPredicate})(x::Trace) = ϕ(x.x)    # at the trace's first sample

begin
	struct Negation{F} <: Formula
		ϕ_inner::F
	end

	(ϕ::Negation)(x) = .¬ϕ.ϕ_inner(x)
	ρ(xₜ, ϕ::Negation) = -ρ(xₜ, ϕ.ϕ_inner)
	ρ̃(xₜ, ϕ::Negation, w=W) = -ρ̃(xₜ, ϕ.ϕ_inner, w)
	ρ(x, ϕ::Negation, ::Colon) = -ρ(x, ϕ.ϕ_inner, :)
    ρ̃_vec(x, ϕ::Negation, w=W) = -ρ̃_vec(x, ϕ.ϕ_inner, w)
end


# Number of time steps: columns of an n × T matrix, elements of a vector (or 1 for
# the single sample the vector path hands to a child formula).
nsamples(x::AbstractMatrix) = size(x, 2)
nsamples(x) = length(x)

# The interval as sample indices of an index-based (Vector / Matrix) signal. The Trace
# methods read `ϕ.I` directly as times and never call this.
time_interval_error(I) = ArgumentError("time interval $I needs a Trace with time stamps; \
	on a Vector/Matrix signal use a sample-index interval such as 1:5")
index_range(I::IndexInterval, x) = I
index_range(::Missing, x)        = 1:nsamples(x)   # no interval: the whole signal
index_range(I::TimeInterval, x)  = throw(time_interval_error(I))
get_interval(ϕ::Formula, x)      = index_range(ϕ.I, x)
valid_length(v) = something(findfirst(isnan, v), length(v) + 1) - 1

global W = 1

function logsumexp(x)
	m = maximum(x)
	return m + log(sum(exp(xᵢ - m) for xᵢ in x))
end

function _smoothmin(x, w; stable=false)
	if stable
		xw = -x / w
		e = exp.(xw .- logsumexp(xw)) # used for numerical stability
		return sum(x .* e) / sum(e)
	else
		return -log(sum(exp.(-w*x)))/w
	end
end

smoothmin(x::AbstractVector, w=W) = w == 0 ?  minimum(x) : _smoothmin(x, w)
smoothmin(x1::Real, x2::Real, w=W) = smoothmin([x1, x2], w)

begin
	struct Conjunction <: Formula
		ϕ::Formula
		ψ::Formula
	end
	
	(q::Conjunction)(x) = all(q.ϕ(x) .∧ q.ψ(x))

	ρ(xₜ, q::Conjunction) = min.(ρ(xₜ, q.ϕ), ρ(xₜ, q.ψ))
	ρ̃(xₜ, q::Conjunction, w=W) = smoothmin.(ρ̃(xₜ, q.ϕ, w), ρ̃(xₜ, q.ψ, w), w)
		

    function ρ(x, q::Conjunction, ::Colon)
		a, b = ρ(x, q.ϕ, :), ρ(x, q.ψ, :)
		n_valid = min(valid_length(a), valid_length(b))
		return vcat(map(min, @view(a[1:n_valid]), @view(b[1:n_valid])), fill(NaN, length(a) - n_valid))
	end
    
	function ρ̃_vec(x, q::Conjunction, w=W)
		a, b = ρ̃_vec(x, q.ϕ, w), ρ̃_vec(x, q.ψ, w)
		n_valid = min(valid_length(a), valid_length(b))
		return vcat(map((ai, bi) -> smoothmin(ai, bi, w), @view(a[1:n_valid]), @view(b[1:n_valid])), fill(NaN, length(a) - n_valid))
	end
end

begin
	struct Always{F<:Formula, I<:Interval} <: Formula
		ϕ::F#Formula
		I::I#Interval
	end

	(□::Always)(x::Union{Real, AbstractVector}) = all(□.ϕ(x[t]) for t ∈ checked_interval(□, x))
	ρ(x::Union{Real, AbstractVector}, □::Always) = minimum(ρ(x[t′], □.ϕ) for t′ ∈ checked_interval(□, x))
	ρ̃(x, □::Always, w=W) = smoothmin([ρ̃(x[t′], □.ϕ, w) for t′ ∈ checked_interval(□, x)], w)

	function (□::Always)(x::AbstractMatrix)
		T = size(x, 2)
		for _t in checked_interval(□, x)
			□.ϕ(view(x, :, _t:T)) || return false   # child sees the rest of the signal, as in ρ
		end
		return true
	end

	# Boolean □ϕ on a Trace, at its first sample t: ϕ holds at every sample in [t + a, t + b]
	# (to the end of the trace without an interval). The child at sample k sees the trace
	# from k on. `&` evaluates every child (no early exit), so a nested window that runs
	# past the end of the trace is rejected, as in ρ.
	function (□::Always{<:Formula, <:Union{TimeInterval, Missing}})(x::Trace)
		ts, T = x.t, length(x.t)
		ismissing(□.I) || first(ts) + last(□.I) <= last(ts) + window_tol(ts) ||
			throw(ArgumentError("interval $(□.I) runs past the end of the trace (horizon)"))
		w = resolve_interval(x, □, first(ts))
		isempty(w) && throw(ArgumentError("no trace sample in the interval $(□.I)"))
		return mapreduce(k -> □.ϕ(Trace(view(x.x, :, k:T), view(ts, k:T))), &, w)
	end
	
	function ρ(x::AbstractMatrix, □::Always)
		T = size(x, 2)
		_I = checked_interval(□, x)
		return mapreduce(min, _I) do _t
			ρ(view(x, :, _t:T), □.ϕ)
		end
	end
	function ρ̃(x::AbstractMatrix, □::Always, w=W)
		T = size(x, 2)
		_I = checked_interval(□, x)
		_sm = (a, b) -> smoothmin(a, b, w)
		return mapreduce(_sm, _I) do _t
			ρ̃(view(x, :, _t:T), □.ϕ, w)
		end
	end
	
	function ρ(x::AbstractMatrix, □::Always, ::Colon)
		rhos_children = ρ(x, □.ϕ, :)
		n_out, window = vec_windows(□, x, valid_length(rhos_children))
		return vcat(map(_t -> minimum(@view rhos_children[window(_t)]), 1:n_out),
			fill(NaN, nsamples(x) - n_out))
	end
    
	# Signal-to-signal robustness evaluation, padded by NaN for time stamps in which the
	# spec reaches beyond the signal. Recursive evaluation of children specs. FOllows the
	# definition by Fainekos and Pappas
    function ρ(x::Trace, □::Always{<:Formula, <:Union{TimeInterval, Missing}}, ::Colon)
		ts = x.t
		T = length(ts)
		unbounded = ismissing(□.I)                   # no interval: to the end of the trace
		lo, hi = unbounded ? (0, 0) : (first(□.I), last(□.I))
		rhos_children = ρ(x, □.ϕ, :)                # child series, aligned to samples
		vl = valid_length(rhos_children)
		t_end = float(last(ts))
		tol = window_tol(ts)                         # window-edge fuzz
		gap_at = 0                                   # first entry a sampling gap left unevaluable
		ρG = fill(convert(float(eltype(rhos_children)), NaN), T)  # child eltype, so AD duals fit
		for k in 1:T
			t_hi = unbounded ? t_end : ts[k] + hi    # end of entry k's window
			t_hi > t_end + tol && break              # runs past the trace: undefined from here on
			w = resolve_interval(x, □, ts[k])        # samples in entry k's window
			last(w) > vl && break                    # needs an undefined child entry
			if isempty(w)
				gap_at == 0 && (gap_at = k)          # no sample in this window
				continue
			end
			@assert gap_at == 0 """
				ρ(::Trace, □, ::Colon): entry $gap_at (t=$(ts[gap_at])) has no trace \
				sample in its [t+$lo, t+$hi] window, yet entry $k (t=$(ts[k])) does — \
				the result cannot be a contiguous NaN-padded prefix without silently \
				dropping the gap. Resample the trace so every evaluation point in \
				[$(ts[1]), $(ts[k])] has a sample within [$lo, $hi] of it."""
			ρG[k] = minimum(@view rhos_children[w])
		end
		return ρG
	end
    
    
	function ρ̃_vec(x::AbstractMatrix, □::Always, w=W)
		rhos_children = ρ̃_vec(x, □.ϕ, w)
		n_out, window = vec_windows(□, x, valid_length(rhos_children))
		return vcat(map(_t -> smoothmin(@view(rhos_children[window(_t)]), w), 1:n_out),
			fill(NaN, nsamples(x) - n_out))
	end	
end

md"""
## Smooth maximum
$$\widetilde{\max}(x; w) = \frac{\sum_i^n x_i \exp(x_i/w)}{\sum_j^n \exp(x_j/w)}$$
"""

function _smoothmax(x, w; stable=false)
	if stable
		xw = x / w
		e = exp.(xw .- logsumexp(xw)) # used for numerical stability
		return sum(x .* e) / sum(e)
	else	
		return log(sum(exp.(w*x)))/w
	end
end

smoothmax(x::AbstractVector, w=W) = w == 0 ? maximum(x) : _smoothmax(x, w)
smoothmax(x1::Real, x2::Real, w=W) = smoothmax([x1,x2], w)

begin
	struct Disjunction <: Formula
		ϕ::Formula
		ψ::Formula
	end
	
	(q::Disjunction)(x::Union{Real, AbstractVector}) = any(q.ϕ(x) .∨ q.ψ(x))
	ρ(xₜ::Union{Real, AbstractVector}, q::Disjunction) = max.(ρ(xₜ, q.ϕ), ρ(xₜ, q.ψ))
	
	(q::Disjunction)(x::Union{AbstractMatrix, Trace}) = q.ϕ(x) ∨ q.ψ(x)
	ρ(x, q::Disjunction) = max(ρ(x, q.ϕ), ρ(x, q.ψ))
	
	ρ̃(xₜ, q::Disjunction, w=W) = smoothmax.(ρ̃(xₜ, q.ϕ, w), ρ̃(xₜ, q.ψ, w), w)

    function ρ(x, q::Disjunction, ::Colon)
		a, b = ρ(x, q.ϕ, :), ρ(x, q.ψ, :)
		n_valid = min(valid_length(a), valid_length(b))
		return vcat(map(max, @view(a[1:n_valid]), @view(b[1:n_valid])), fill(NaN, length(a) - n_valid))
	end

	function ρ̃_vec(x, q::Disjunction, w=W)
		a, b = ρ̃_vec(x, q.ϕ, w), ρ̃_vec(x, q.ψ, w)
		n_valid = min(valid_length(a), valid_length(b))
		return vcat(map((ai, bi) -> smoothmax(ai, bi, w), @view(a[1:n_valid]), @view(b[1:n_valid])), fill(NaN, length(a) - n_valid))
	end
end

begin
	struct Implication <: Formula
		ϕ::Formula
		ψ::Formula
	end
	
	(q::Implication)(x) = q.ϕ(x) .⟹ q.ψ(x)

	ρ(xₜ, q::Implication) = max.(-ρ(xₜ, q.ϕ), ρ(xₜ, q.ψ))
	ρ̃(xₜ, q::Implication, w=W) = smoothmax.(-ρ̃(xₜ, q.ϕ, w), ρ̃(xₜ, q.ψ, w), w)
end

begin
	struct Biconditional <: Formula
		ϕ::Formula
		ψ::Formula
	end
	
	(q::Biconditional)(x) = q.ϕ(x) .⟺ q.ψ(x)

	ρ(xₜ, q::Biconditional) =
		ρ(xₜ, Conjunction(Implication(q.ϕ, q.ψ), Implication(q.ψ, q.ϕ)))
	ρ̃(xₜ, q::Biconditional, w=W) =
		ρ̃(xₜ, Conjunction(Implication(q.ϕ, q.ψ), Implication(q.ψ, q.ϕ)), w)
end

#Slack varialbe for comparing edges with timestamps `ts`. A grid built by
# summing steps drifts from its nominal times (e.g. summing 0.1 puts 4th sample at
# 0.3000...004), but that sample must still count as t = 0.3.
window_tol(ts) = 1e-9 * max(1.0, abs(float(first(ts))), abs(float(last(ts))))

# Sample indices of the trace whose time lies in the interval of ϕ seen from t_now.
function resolve_interval(x::Trace, ϕ::Formula, t_now::Real)
	ts = x.t
	t_lo = ismissing(ϕ.I) ? t_now    : t_now + first(ϕ.I)
	t_hi = ismissing(ϕ.I) ? last(ts) : t_now + last(ϕ.I)
	tol  = window_tol(ts)
	return searchsortedfirst(ts, t_lo - tol):searchsortedlast(ts, t_hi + tol)
end

begin
	struct Eventually{F<:Formula, I<:Interval} <: Formula
		ϕ::F
		I::I
	end

	(◊::Eventually)(x::Union{Real, AbstractVector}) = any(◊.ϕ(x[t]) for t ∈ checked_interval(◊, x))
	ρ(x::Union{Real, AbstractVector}, ◊::Eventually) = maximum(ρ(x[t′], ◊.ϕ) for t′ ∈ checked_interval(◊, x))
	ρ̃(x, ◊::Eventually, w=W) = smoothmax([ρ̃(x[t′], ◊.ϕ, w) for t′ ∈ checked_interval(◊, x)], w)
	
	function (◊::Eventually)(x::AbstractMatrix)
		T = size(x, 2)
		for _t in checked_interval(◊, x)
			◊.ϕ(view(x, :, _t:T)) && return true    # child sees the rest of the signal, as in ρ
		end
		return false
	end

	function (◊::Eventually{<:Formula, <:Union{TimeInterval, Missing}})(x::Trace)
		ts, T = x.t, length(x.t)
		ismissing(◊.I) || first(ts) + last(◊.I) <= last(ts) + window_tol(ts) ||
			throw(ArgumentError("interval $(◊.I) runs past the end of the trace (horizon)"))
		w = resolve_interval(x, ◊, first(ts))
		isempty(w) && throw(ArgumentError("no trace sample in the interval $(◊.I)"))
		return mapreduce(k -> ◊.ϕ(Trace(view(x.x, :, k:T), view(ts, k:T))), |, w)
	end
	
	function ρ(x::AbstractMatrix, ◊::Eventually)
		T = size(x, 2)
		_I = checked_interval(◊, x)
		return mapreduce(max, _I) do _t
			ρ(view(x, :, _t:T), ◊.ϕ)
		end
	end
	
	function ρ̃(x::AbstractMatrix, ◊::Eventually, w=W)
		T = size(x, 2)
		_I = checked_interval(◊, x)
		_sm = (a, b) -> smoothmax(a, b, w)
		return mapreduce(_sm, _I) do _t
			ρ̃(view(x, :, _t:T), ◊.ϕ, w)
		end
	end
	
    function ρ(x::AbstractMatrix, ◊::Eventually, ::Colon)
		rhos_children = ρ(x, ◊.ϕ, :)
		n_out, window = vec_windows(◊, x, valid_length(rhos_children))
		return vcat(map(_t -> maximum(@view rhos_children[window(_t)]), 1:n_out),
			fill(NaN, nsamples(x) - n_out))
	end
	
    function ρ(x::Trace, ◊::Eventually{<:Formula, <:Union{TimeInterval, Missing}}, ::Colon)
		ts = x.t
		T = length(ts)
		unbounded = ismissing(◊.I)                   # no interval: to the end of the trace
		lo, hi = unbounded ? (0, 0) : (first(◊.I), last(◊.I))
		rhos_children = ρ(x, ◊.ϕ, :)                # child series, aligned to samples
		vl = valid_length(rhos_children)
		t_end = float(last(ts))
		tol = window_tol(ts)                         # window-edge fuzz
		gap_at = 0                                   # first entry a sampling gap left unevaluable
		ρF = fill(convert(float(eltype(rhos_children)), NaN), T)  # child eltype, so AD duals fit
		for k in 1:T
			t_hi = unbounded ? t_end : ts[k] + hi    # end of entry k's window
			t_hi > t_end + tol && break              # runs past the trace: undefined from here on
			w = resolve_interval(x, ◊, ts[k])        # samples in entry k's window
			last(w) > vl && break                    # needs an undefined child entry
			if isempty(w)
				gap_at == 0 && (gap_at = k)          # no sample in this window
				continue
			end
			@assert gap_at == 0 """
				ρ(::Trace, ◊, ::Colon): entry $gap_at (t=$(ts[gap_at])) has no trace \
				sample in its [t+$lo, t+$hi] window, yet entry $k (t=$(ts[k])) does — \
				the result cannot be a contiguous NaN-padded prefix without silently \
				dropping the gap. Resample the trace so every evaluation point in \
				[$(ts[1]), $(ts[k])] has a sample within [$lo, $hi] of it."""
			ρF[k] = maximum(@view rhos_children[w])
		end
		return ρF
	end
	
	function ρ̃_vec(x::AbstractMatrix, ◊::Eventually, w=W)
		rhos_children = ρ̃_vec(x, ◊.ϕ, w)
		n_out, window = vec_windows(◊, x, valid_length(rhos_children))
		return vcat(map(_t -> smoothmax(@view(rhos_children[window(_t)]), w), 1:n_out),
			fill(NaN, nsamples(x) - n_out))
	end
end


begin
	struct Until <: Formula
		ϕ::Formula
		ψ::Formula
		I::Interval
	end
	
	function (𝒰::Until)(x)
		ϕ, ψ, I = 𝒰.ϕ, 𝒰.ψ, checked_interval(𝒰, x)
		#! Isn't the order of ϕ and ψ reversed here if it is to be read as "ϕ until ψ". Errors on test row 452.
		return any(ψ(x[i]) && all(ϕ(x[j]) for j ∈ first(I):i-1) for i ∈ I)
	end

	function ρ(x, 𝒰::Until)
		ϕ, ψ, I = 𝒰.ϕ, 𝒰.ψ, checked_interval(𝒰, x)
		return maximum(map(I) do t′
			ρ1 = ρ(x[t′], ψ)
			ρ2_trace = [ρ(x[t′′], ϕ) for t′′ ∈ 1:t′-1]
			ρ2 = isempty(ρ2_trace) ? 10e100 : minimum(ρ2_trace)
			min(ρ1, ρ2)
		end)
	end
	
	function ρ̃(x, 𝒰::Until, w=W)
		ϕ, ψ, I = 𝒰.ϕ, 𝒰.ψ, checked_interval(𝒰, x)
		return smoothmax(map(I) do t′
			ρ̃1 = ρ̃(x[t′], ψ, w)
			ρ̃2_trace = [ρ̃(x[t′′], ϕ, w) for t′′ ∈ 1:t′-1]
			ρ̃2 = isempty(ρ̃2_trace) ? 10e100 : smoothmin(ρ̃2_trace, w)
			smoothmin([ρ̃1, ρ̃2], w)
		end, w)
	end
end

const TemporalOperator = Union{Eventually, Always, Until}
ρ(x::Trace, 𝒯::T) where {T<:TemporalOperator}= ρ(x, 𝒯, :)[1]

# Strict end-of-signal semantics for Vector/Matrix signals. `horizon(ϕ)` is how many
# samples ϕ looks ahead (an interval 1:b reaches b - 1); an evaluation is defined only
# if the signal covers it.
horizon(::Union{Atomic, AtomicFunction, Predicate, FlippedPredicate}) = 0
horizon(ϕ::Negation) = horizon(ϕ.ϕ_inner)
horizon(ϕ::Union{Conjunction, Disjunction, Implication, Biconditional}) = max(horizon(ϕ.ϕ), horizon(ϕ.ψ))
horizon(ϕ::Union{Always, Eventually}) = op_horizon(ϕ.I, horizon(ϕ.ϕ))
horizon(ϕ::Until) = op_horizon(ϕ.I, max(horizon(ϕ.ϕ), horizon(ϕ.ψ)))
op_horizon(I::IndexInterval, h) = (last(I) - 1) + h
op_horizon(::Missing, h)        = h == 0 ? 0 : Inf   # to the end: a bounded child never fits
op_horizon(I::TimeInterval, h)  = throw(time_interval_error(I))

# Scalar ρ / ρ̃ and boolean evaluation answer at the first sample, so the signal must
# cover ϕ's whole horizon. (ρ_vec marks such entries NaN instead.)
function checked_interval(ϕ::Formula, x)
	I = get_interval(ϕ, x)
	need, have = horizon(ϕ) + 1, nsamples(x)
	need <= have || throw(ArgumentError(isfinite(need) ?
		"formula needs $need samples (its horizon) but the signal has $have" :
		"a bounded interval nested inside one without an interval runs past the end of any signal"))
	return I
end

# Entry windows for the vectorised Vector/Matrix path: entry t ≤ n_out reduces the
# child over window(t). Later entries would need samples past the end or undefined
# child entries (vl = number of defined child entries), so they are NaN.
function vec_windows(ϕ::Formula, x, vl)
	T = nsamples(x)
	ismissing(ϕ.I) && return (vl == T ? T : 0), t -> t:T   # no interval: to the end
	I = get_interval(ϕ, x)
	a, b = first(I), last(I)
	return max(min(T - b + 1, vl - b + 1), 0), t -> (t + a - 1):(t + b - 1)
end

robustness(xₜ, ϕ::Formula, w=0) = w == 0 ? ρ(xₜ, ϕ) : ρ̃(xₜ, ϕ, w)

smooth_robustness = ρ̃

# Gradients

∇ρ(x, ϕ) = first(jacobian(x->ρ(x, ϕ), x))
∇ρ̃(x, ϕ, w=W) = first(jacobian(x->ρ̃(x, ϕ, w), x))

# Robustness helpers
is_conjunction(head) = head ∈ [:(&&), :∧]
is_disjunction(head) = head ∈ [:(||), :∨]
is_junction(head) = is_conjunction(head) || is_disjunction(head)

function split_lambda(λ)
	var, body = λ.args
	if body.head == :block
		body = body.args[1]
	end
	return var, body
end

# ╔═╡ 15dc4645-b08e-4a5a-a65d-1858b948f324
function split_predicate(ϕ)
	var, body = split_lambda(ϕ)
	μ_body, c = body.args[2:3]
	μ = Expr(:(->), var, μ_body)
	return μ, c
end

function strip_negation(ϕ)
	if ϕ.head == :call
		# negation outside lambda definition ¬(x->x)
		return ϕ.args[2]
	else
		var, body = split_lambda(ϕ)
		formula = body.args[end]
		if formula.args[1] ∈ [:(¬), :(!)]
			inner = formula.args[end]
		else
			inner = formula
		end
		return Expr(:(->), var, inner)
	end
end

function split_junction(ϕ_ψ)
	if ϕ_ψ.head == :(->)
		var = ϕ_ψ.args[1]
		head = ϕ_ψ.args[2].args[1].head
		ϕ = Expr(:(->), var, ϕ_ψ.args[2].args[1].args[1])
		ψ = Expr(:(->), var, ϕ_ψ.args[2].args[1].args[2])
	else
		head = ϕ_ψ.head
		ϕ, ψ = ϕ_ψ.args[end-1:end]
	end
	return ϕ, ψ, head
end

function split_interval(interval_ex)
	interval = eval(interval_ex)
	a, b = first(interval), last(interval)
	a, b = ceil(Int, a), floor(Int, b)
	I = a:b
	return I
end

function split_interval(interval_ex::Tuple{Real, Real})
	return interval_ex
end

function split_temporal(temporal_ϕ)
	if length(temporal_ϕ.args) == 3
		interval_ex = temporal_ϕ.args[2]
		#I = split_interval(interval_ex)
		I = split_interval(eval(interval_ex))
		ϕ_ex = temporal_ϕ.args[3]
	else
		I = missing
		ϕ_ex = temporal_ϕ.args[2]
	end
	return (ϕ_ex, I)
end

function split_until(until)
	if length(until.args) == 4
		interval_ex = until.args[2]
		I = split_interval(eval(interval_ex))   # as in split_temporal: keeps a tuple
		ϕ_ex, ψ_ex = until.args[3:4]
	else
		I = missing
		ϕ_ex, ψ_ex = until.args[2:3]
	end
	return (ϕ_ex, ψ_ex, I)
end

function parse_formula(ex)
	ex = Base.remove_linenums!(ex)
	if ex isa Formula
		return ex
	elseif ex isa Symbol
		return esc(ex) # assume the Symbol is a @formula that is already parsed
	elseif is_junction(ex.head)
		return parse_junction(ex)
	else
		var, body = ex.args
        body = Base.remove_linenums!(body)
        if var ∈ [:◊, :□]
            ϕ_ex, I = split_temporal(ex)
            ϕ = parse_formula(ϕ_ex)
            if var == :◊
                return :(Eventually($ϕ, $I))
            elseif var == :□
                return :(Always($ϕ, $I))
            end
        elseif var == :𝒰
            ϕ_ex, ψ_ex, I = split_until(ex)
            ϕ = parse_formula(ϕ_ex)
            ψ = parse_formula(ψ_ex)
            return :(Until($ϕ, $ψ, $I))
		elseif var ∈ [:¬, :!]
			ϕ_inner = parse_formula(strip_negation(ex))
			return :(Negation($ϕ_inner))
		else
			core = body.head == :block ? body.args[end] : body
			if typeof(core) == Bool
				return :(Atomic(value=$(esc(core))))
			else
				if is_junction(core.head)
					return parse_junction(ex)
				elseif var ∈ (:⟺, :(==), :(!=), :⟹) || is_junction(var)
					ϕ_ex, ψ_ex, _ = split_junction(ex)
					ϕ = parse_formula(ϕ_ex)
					ψ = parse_formula(ψ_ex)
					if var ∈ [:⟺, :(==)]
						return :(Biconditional($ϕ, $ψ))
					elseif var == :(!=)
						return :(Negation(Biconditional($ϕ, $ψ)))
					elseif var == :⟹
						return :(Implication($ϕ, $ψ))
					elseif is_conjunction(var)
						return :(Conjunction($ϕ, $ψ))
					elseif is_disjunction(var)
						return :(Disjunction($ϕ, $ψ))
					end
				elseif var ∈ [:¬, :!]
					ϕ_inner = parse_formula(strip_negation(ex))
					return :(Negation($ϕ_inner))
				else
					formula_type = core.args[1]
					if formula_type ∈ [:¬, :!]
						ϕ_inner = parse_formula(strip_negation(ex))
						return :(Negation($ϕ_inner))
					elseif formula_type == :>
						μ, c = split_predicate(ex)
						return :(Predicate($(esc(μ)), $c))
					elseif formula_type == :<
						μ, c = split_predicate(ex)
						return :(FlippedPredicate($(esc(μ)), $c))
					elseif formula_type ∈ [:⟺, :(==)] #TODO: This doesn't necessarily play nicely with robust semantics (returns 0 if true).
						μ, c = split_predicate(ex)
						return :(Conjunction(Negation(Predicate($(esc(μ)), $c)), Negation(FlippedPredicate($(esc(μ)), $c))))
					elseif formula_type == :(!=)
						μ, c = split_predicate(ex)
						return :(Disjunction(FlippedPredicate($(esc(μ)), $c), Predicate($(esc(μ)), $c)))
					elseif is_junction(formula_type)
						return parse_junction(ex)
					elseif ex.head == :(->)
						return :(AtomicFunction(f=$(esc(ex))))
					else
						error("""
						No formula parser for:
							formula_type = $(formula_type)
							var = $var
							core = $core
							core.head = $(core.head)
							core.args = $(core.args)
							body = $body
							ex = $ex
							ex.head = $(ex.head)
							ex.args = $(ex.args)""")
					end
				end
            end
        end
    end
end

macro formula(ex)
	return parse_formula(ex)
end

eventually = @formula 𝒰(xₜ->true, xₜ -> xₜ > 0) # alternate derived form
always = @formula ¬◊(¬(xₜ -> xₜ > 0))

⊤ = @formula xₜ -> true
⊥ = @formula xₜ -> false

function parse_junction(ex)
	ϕ_ex, ψ_ex, head = split_junction(ex)
	ϕ = parse_formula(ϕ_ex)
	ψ = parse_formula(ψ_ex)
	if is_conjunction(head)
		return :(Conjunction($ϕ, $ψ))
	elseif is_disjunction(head)
		return :(Disjunction($ϕ, $ψ))
	else
		error("No junction head for $(head).")
	end
end

Broadcast.broadcastable(ϕ::Formula) = Ref(ϕ)