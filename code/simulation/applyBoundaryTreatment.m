function [xAdjusted,absorbed,stats] = applyBoundaryTreatment(xProposed,absorbed,treatment)
%APPLYBOUNDARYTREATMENT Apply a numerical rule at the zero boundary.
%
%   [xAdjusted, absorbed, stats] = applyBoundaryTreatment( ...
%       xProposed, absorbed, treatment)
%
%   Numerical methods for stochastic differential equations, such as
%   Euler--Maruyama and Milstein, can produce negative proposals even when
%   the exact SDE is intended to remain nonnegative. This function applies
%   one explicit rule for handling proposals at or below x = 0.
%
%   The operation is elementwise. Therefore, xProposed and absorbed may be
%   scalars, vectors, matrices, or arrays representing many simulated paths.
%
% INPUTS
%
%   xProposed
%       A real, finite numeric array containing the raw state values proposed
%       by one numerical simulation step.
%
%       Example:
%           xProposed = [2.5, -0.4, 0, 8.1];
%
%   absorbed
%       A logical or numeric array having the same size as xProposed.
%
%       In 'absorb_zero' mode, absorbed(i) indicates whether path i reached
%       the absorbing zero boundary during an earlier step. Once a path is
%       absorbed, it remains exactly zero in all future calls.
%
%       For 'none', 'truncate_zero', and 'reflect_zero', persistent
%       absorption is not used, and the returned absorbed array is set to
%       false.
%
%       When absorbed is omitted or empty, the function initializes it as
%
%           false(size(xProposed)).
%
%   treatment
%       A character vector or string selecting one of the following rules:
%
%       'none'
%           Return the raw numerical proposal without modification,
%           including any negative values.
%
%           This mode is useful for diagnostics, for example when measuring
%           how often a numerical scheme proposes negative populations.
%
%       'absorb_zero'
%           Set every proposal satisfying xProposed <= 0 to zero and mark
%           that path as absorbed.
%
%           Previously absorbed paths also remain at zero, even if a later
%           numerical proposal is positive.
%
%           This is the appropriate rule when zero represents permanent
%           extinction.
%
%       'truncate_zero'
%           Replace negative proposals by zero:
%
%               xAdjusted = max(xProposed, 0).
%
%           Exact zeros remain zero, but no persistent absorption is stored.
%           Therefore, a path at zero may become positive in a later step.
%
%       'reflect_zero'
%           Replace negative proposals by their absolute values:
%
%               xAdjusted = abs(xProposed).
%
%           For example, a proposal of -0.4 becomes 0.4. No persistent
%           absorption is stored.
%
% OUTPUTS
%
%   xAdjusted
%       The state values after applying the selected boundary treatment.
%
%   absorbed
%       Logical array containing the updated absorption status.
%
%       This output has persistent meaning only in 'absorb_zero' mode.
%       For all other modes, every entry is returned as false.
%
%   stats
%       Structure containing diagnostic information:
%
%       stats.treatment
%           Normalized lowercase name of the selected treatment.
%
%       stats.number_negative_proposals
%           Number of entries satisfying xProposed < 0.
%
%       stats.number_nonpositive_proposals
%           Number of entries satisfying xProposed <= 0.
%
%       stats.number_adjusted
%           Number of numerical values changed by the treatment.
%
%       stats.number_newly_absorbed
%           Number of paths entering the absorbed state during this call.
%
%       stats.number_absorbed
%           Total number of absorbed paths after this call.
%
% EXAMPLE 1: ABSORBING EXTINCTION BOUNDARY
%
%   xProposed = [2.5, -0.4, 0, 8.1];
%   absorbed  = [false, false, false, true];
%
%   [xAdjusted, absorbed, stats] = applyBoundaryTreatment( ...
%       xProposed, absorbed, 'absorb_zero');
%
%   Results:
%       xAdjusted = [2.5, 0, 0, 0]
%       absorbed  = [false, true, true, true]
%
%   The fourth path remains zero because it was already absorbed before the
%   current call.
%
% EXAMPLE 2: TRUNCATION WITHOUT PERSISTENT ABSORPTION
%
%   [xAdjusted, absorbed] = applyBoundaryTreatment( ...
%       [2.5, -0.4, 0, 8.1], [], 'truncate_zero');
%
%   Results:
%       xAdjusted = [2.5, 0, 0, 8.1]
%       absorbed  = [false, false, false, false]
%
% IMPORTANT MODELING NOTE
%
%   The four treatments are not mathematically equivalent. They can produce
%   different extinction probabilities, boundary-hitting times, and fitted
%   parameter estimates.
%
%   For the tumor-growth SDEs with an absorbing extinction boundary,
%   'absorb_zero' is usually the treatment most consistent with the exact
%   model. The other treatments should be regarded as numerical conventions
%   or diagnostic alternatives.
%
% See also MAX, ABS, NNZ, VALIDATEATTRIBUTES.

    validateattributes(xProposed,{'numeric'},{'real','finite'},mfilename,'xProposed',1);
    if nargin < 2 || isempty(absorbed)
        absorbed = false(size(xProposed));
    end
    validateattributes(absorbed,{'logical','numeric'}, ...
        {'size',size(xProposed)},mfilename,'absorbed',2);
    absorbed = logical(absorbed);
    key = lower(strtrim(char(string(treatment))));
    assert(any(strcmp(key,{'none','absorb_zero','truncate_zero','reflect_zero'})), ...
        'applyBoundaryTreatment:badTreatment', ...
        'Unknown boundary treatment %s.',key);

    negative = xProposed<0;
    nonpositive = xProposed<=0;
    previouslyAbsorbed = absorbed;
    switch key
        case 'none'
            xAdjusted = xProposed;
            absorbed(:) = false;
            adjusted = false(size(xProposed));
            newlyAbsorbed = false(size(xProposed));
        case 'absorb_zero'
            newlyAbsorbed = nonpositive & ~previouslyAbsorbed;
            absorbed = previouslyAbsorbed | nonpositive;
            xAdjusted = xProposed;
            xAdjusted(absorbed) = 0;
            adjusted = absorbed & (xProposed~=0);
        case 'truncate_zero'
            xAdjusted = max(xProposed,0);
            absorbed(:) = false;
            adjusted = negative;
            newlyAbsorbed = false(size(xProposed));
        case 'reflect_zero'
            xAdjusted = abs(xProposed);
            absorbed(:) = false;
            adjusted = negative;
            newlyAbsorbed = false(size(xProposed));
    end

    stats = struct();
    stats.treatment = key;
    stats.number_negative_proposals = nnz(negative);
    stats.number_nonpositive_proposals = nnz(nonpositive);
    stats.number_adjusted = nnz(adjusted);
    stats.number_newly_absorbed = nnz(newlyAbsorbed);
    stats.number_absorbed = nnz(absorbed);
end
