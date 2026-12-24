function criteria = computeInformationCriteria(logLik,k,n)
%COMPUTEINFORMATIONCRITERIA Compute AIC, small-sample AICc, and BIC.
%
%   CRITERIA = COMPUTEINFORMATIONCRITERIA(LOGLIK,K,N)
%
% INPUTS
%   logLik  Finite scalar maximized log-likelihood value. Because the fitting
%           functions minimize NLL, they pass logLik = -NLL_best.
%   k       Nonnegative integer number of estimated free parameters.
%   n       Positive integer number of transitions actually used in the
%           likelihood after endpoint handling.
%
% OUTPUT
%   criteria  Scalar structure with fields:
%               logLik, k, n, AIC, AICc, BIC.
%
% FORMULAS
%   AIC  = 2*k - 2*logLik
%   BIC  = k*log(n) - 2*logLik
%   AICc = AIC + 2*k*(k+1)/(n-k-1), when n > k+1.
%
%   If n <= k+1, the AICc correction is undefined/noninformative and this
%   function returns AICc = Inf rather than dividing by zero or a negative
%   denominator.
%
% INTERPRETATION
%   Lower values indicate a better tradeoff between fit and complexity within
%   a candidate set fitted to the same data under the same likelihood. Raw
%   values from different likelihood definitions or different transition sets
%   should not be compared.
%
% EXAMPLE
%   c = computeInformationCriteria(-125.4,4,80);
%
% SEE ALSO
%   fitOneModel, fitAllModels.

    validateattributes(logLik,{'numeric'},{'scalar','real','finite'},mfilename,'logLik');
    validateattributes(k,{'numeric'},{'scalar','integer','nonnegative'},mfilename,'k');
    validateattributes(n,{'numeric'},{'scalar','integer','positive'},mfilename,'n');
% Compute the three criteria from one maximized likelihood.
    AIC=2*k-2*logLik;
    BIC=k*log(n)-2*logLik;
    if n>k+1
        AICc=AIC+(2*k*(k+1))/(n-k-1);
    else
        AICc=Inf;
    end
    criteria=struct('logLik',double(logLik),'k',double(k),'n',double(n), ...
        'AIC',AIC,'AICc',AICc,'BIC',BIC);
end
