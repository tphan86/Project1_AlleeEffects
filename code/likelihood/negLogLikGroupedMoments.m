function [nll,details] = negLogLikGroupedMoments(theta,momentData,model,options)
%NEGLOGLIKGROUPEDMOMENTS Gaussian likelihood for grouped mean and variance.
%
%   [NLL,DETAILS] = NEGLOLLIKGROUPEDMOMENTS(THETA,MOMENTDATA,MODEL,OPTIONS)
%
% The default target follows the structure of Johnson et al. (2019),
% Eqs. 24--25: observed means and observed variances are Gaussian around
% model-predicted means and variances, standardized by their own sampling
% uncertainties. Equal influence is prespecified with weight_mean=1 and
% weight_variance=1. Alternative weights are sensitivity analyses, not a
% post-hoc replacement for the equal-weight result.

    if nargin<4 || isempty(options), options=struct(); end
    options=defaults(options);
    details=emptyDetails(options);
    try
        [prediction,predictionDetails]=predictGroupedMoments( ...
            model,theta,momentData,options.prediction_options);
        eligible=momentData.likelihood_eligible;
        if ~all(prediction.valid(eligible))
            nll=options.penalty;
            details.failure_reason="invalid moment prediction";
            details.prediction_details=predictionDetails;
            return
        end
        varianceMean=max(momentData.sampling_variance_mean(eligible), ...
            options.sampling_variance_floor);
        varianceVariance=max( ...
            momentData.sampling_variance_variance(eligible), ...
            options.sampling_variance_floor);
        meanResidual=momentData.observed_mean(eligible)- ...
            prediction.predicted_mean(eligible);
        varianceResidual=momentData.observed_variance(eligible)- ...
            prediction.predicted_variance(eligible);
        zMean=meanResidual./sqrt(varianceMean);
        zVariance=varianceResidual./sqrt(varianceVariance);
        meanTerms=0.5*(log(2*pi*varianceMean)+zMean.^2);
        varianceTerms=0.5*(log(2*pi*varianceVariance)+zVariance.^2);
        meanNLL=sum(meanTerms);
        varianceNLL=sum(varianceTerms);
        nll=options.weight_mean*meanNLL+ ...
            options.weight_variance*varianceNLL;
        if ~isfinite(nll) || ~isreal(nll)
            nll=options.penalty;
            details.failure_reason="nonfinite grouped-moment likelihood";
            return
        end
        details.n_rows=nnz(eligible);
        details.n_components=2*details.n_rows;
        details.mean_component_nll=meanNLL;
        details.variance_component_nll=varianceNLL;
        details.weighted_mean_nll=options.weight_mean*meanNLL;
        details.weighted_variance_nll=options.weight_variance*varianceNLL;
        details.mean_standardized_residuals=zMean;
        details.variance_standardized_residuals=zVariance;
        details.mean_rmse=sqrt(mean(meanResidual.^2));
        details.variance_rmse=sqrt(mean(varianceResidual.^2));
        details.mean_standardized_rmse=sqrt(mean(zMean.^2));
        details.variance_standardized_rmse=sqrt(mean(zVariance.^2));
        details.max_abs_standardized_residual=max(abs([zMean;zVariance]));
        details.prediction=prediction;
        details.prediction_details=predictionDetails;
        details.failure_reason="";
    catch ME
        nll=options.penalty;
        details.failure_reason=string(ME.identifier)+": "+string(ME.message);
    end
end

function options=defaults(options)
    defaults=struct('weight_mean',1,'weight_variance',1, ...
        'sampling_variance_floor',1e-12,'penalty',1e100, ...
        'prediction_options',struct('method','closure'));
    names=fieldnames(defaults);
    for q=1:numel(names)
        if ~isfield(options,names{q}), options.(names{q})=defaults.(names{q}); end
    end
    validateattributes(options.weight_mean,{'numeric'},{'scalar','positive'});
    validateattributes(options.weight_variance,{'numeric'}, ...
        {'scalar','positive'});
end

function details=emptyDetails(options)
    details=struct('n_rows',0,'n_components',0, ...
        'weight_mean',options.weight_mean, ...
        'weight_variance',options.weight_variance, ...
        'mean_component_nll',NaN,'variance_component_nll',NaN, ...
        'weighted_mean_nll',NaN,'weighted_variance_nll',NaN, ...
        'mean_standardized_residuals',[], ...
        'variance_standardized_residuals',[], ...
        'mean_rmse',NaN,'variance_rmse',NaN, ...
        'mean_standardized_rmse',NaN, ...
        'variance_standardized_rmse',NaN, ...
        'max_abs_standardized_residual',NaN, ...
        'prediction',table(),'prediction_details',struct(), ...
        'failure_reason',"");
end
