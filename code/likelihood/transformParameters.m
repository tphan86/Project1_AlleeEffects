function out = transformParameters(x,lb,ub,direction,options)
%TRANSFORMPARAMETERS Convert parameter vectors between bounded and unbounded spaces.
%
%   Z = TRANSFORMPARAMETERS(THETA,LB,UB,'to_unbounded') maps each bounded
%   parameter THETA(j) in the finite interval [LB(j),UB(j)] to a real-valued
%   coordinate Z(j) using a logit transformation.
%
%   THETA = TRANSFORMPARAMETERS(Z,LB,UB,'to_bounded') applies the inverse
%   sigmoid transformation and returns a parameter vector satisfying the
%   supplied bounds.
%
%   ... = TRANSFORMPARAMETERS(...,OPTIONS) also supports ordered parameter
%   pairs, such as A1 < A2 in the hyper-Allee models.
%
% INPUTS
%   x          Numeric parameter vector. Its interpretation depends on
%              DIRECTION:
%                'to_unbounded' : x is a bounded parameter vector THETA.
%                'to_bounded'   : x is an unconstrained vector Z.
%              Row and column inputs are accepted; the output is a row vector.
%
%   lb, ub     Finite lower and upper bound vectors. They must have the same
%              number of elements as x and satisfy UB(j) > LB(j) for every j.
%
%   direction  Character vector or string scalar. Valid values are exactly
%              'to_unbounded' and 'to_bounded' (case-insensitive).
%
%   options    Optional scalar structure:
%                ordered_pairs : N-by-2 matrix of index pairs [i,j]. Each row
%                                imposes out(i)+ordering_gap < out(j).
%                                Default: zeros(0,2), meaning no ordering.
%                ordering_gap  : Nonnegative minimum separation for each
%                                ordered pair. Default: 1e-10.
%
% OUTPUT
%   out        Row vector in the destination coordinate system.
%
% MATHEMATICAL MAP
%   For an ordinary bounded parameter theta in [L,U],
%       p = (theta-L)/(U-L),       z = log(p/(1-p)),
%       theta = L + (U-L)/(1+exp(-z)).
%
%   For an ordered pair [i,j], parameter j is decoded conditionally on i:
%       lower_j = max(LB(j),theta(i)+ordering_gap),
%       theta(j) in [lower_j,UB(j)].
%   Parameter i is also prevented from reaching a value that would make the
%   feasible interval for j empty.
%
% NUMERICAL DETAILS
%   * Probabilities are clipped to [1e-12,1-1e-12] before taking a logit.
%     Consequently, exact bound values map to large finite numbers rather
%     than +/-Inf, and a round trip moves them slightly into the interior.
%   * Sigmoid arguments are clipped to [-700,700] to avoid overflow in exp.
%   * The routine requires finite box bounds; it does not support +/-Inf.
%
% EXAMPLE
%   lb = [0,0]; ub = [10,10];
%   opts = struct('ordered_pairs',[1,2],'ordering_gap',1e-8);
%   z = transformParameters([2,5],lb,ub,'to_unbounded',opts);
%   theta = transformParameters(z,lb,ub,'to_bounded',opts);
%
% USED BY
%   fitOneModel (for bounded fminsearch optimization and start generation).

    if nargin<5 || isempty(options), options=struct(); end
    if ~isfield(options,'ordered_pairs'), options.ordered_pairs=zeros(0,2); end
    if ~isfield(options,'ordering_gap'), options.ordering_gap=1e-10; end
    x=double(x(:).'); lb=double(lb(:).'); ub=double(ub(:).');
    assert(isequal(numel(x),numel(lb),numel(ub)), ...
        'transformParameters:size','x, lb, and ub must have equal length.');
    assert(all(isfinite(lb)) && all(isfinite(ub)) && all(ub>lb), ...
        'transformParameters:bounds','Finite ordered bounds are required.');
    pairs=options.ordered_pairs;
    assert(isnumeric(pairs) && size(pairs,2)==2 && ...
        all(pairs(:)>=1) && all(pairs(:)<=numel(x)), ...
        'transformParameters:orderedPairs','ordered_pairs contains invalid indices.');
    gap=options.ordering_gap;
    validateattributes(gap,{'numeric'},{'scalar','nonnegative','finite'});
    tiny=1e-12;

% Apply either the bounded-to-real logit or the real-to-bounded sigmoid.
    switch lower(char(string(direction)))
% Encode non-upper members first, then conditionally encode ordered uppers.
        case 'to_unbounded'
            out=zeros(size(x));
            pairedUpper=false(size(x));
            for q=1:size(pairs,1), pairedUpper(pairs(q,2))=true; end
            for j=1:numel(x)
                if pairedUpper(j), continue; end
                effectiveUpper=ub(j);
                row=find(pairs(:,1)==j,1);
                if ~isempty(row)
                    effectiveUpper=min(effectiveUpper,ub(pairs(row,2))-gap);
                end
                p=(x(j)-lb(j))/(effectiveUpper-lb(j));
                p=min(max(p,tiny),1-tiny);
                out(j)=log(p/(1-p));
            end
            for q=1:size(pairs,1)
                i=pairs(q,1); j=pairs(q,2);
                conditionalLower=max(lb(j),x(i)+gap);
                assert(conditionalLower<ub(j), ...
                    'transformParameters:infeasibleOrdering','Ordered bounds are infeasible.');
                p=(x(j)-conditionalLower)/(ub(j)-conditionalLower);
                p=min(max(p,tiny),1-tiny);
                out(j)=log(p/(1-p));
            end
% Decode non-upper members first so ordered uppers can depend on them.
        case 'to_bounded'
            sigmoid=@(z) 1./(1+exp(-max(min(z,700),-700)));
            out=zeros(size(x));
            pairedUpper=false(size(x));
            for q=1:size(pairs,1), pairedUpper(pairs(q,2))=true; end
            for j=1:numel(x)
                if pairedUpper(j), continue; end
                effectiveUpper=ub(j);
                row=find(pairs(:,1)==j,1);
                if ~isempty(row)
                    effectiveUpper=min(effectiveUpper,ub(pairs(row,2))-gap);
                end
                out(j)=lb(j)+(effectiveUpper-lb(j))*sigmoid(x(j));
            end
            for q=1:size(pairs,1)
                i=pairs(q,1); j=pairs(q,2);
                conditionalLower=max(lb(j),out(i)+gap);
                assert(conditionalLower<ub(j), ...
                    'transformParameters:infeasibleOrdering','Ordered bounds are infeasible.');
                out(j)=conditionalLower+(ub(j)-conditionalLower)*sigmoid(x(j));
            end
        otherwise
            error('transformParameters:direction', ...
                'direction must be to_unbounded or to_bounded.');
    end
end
