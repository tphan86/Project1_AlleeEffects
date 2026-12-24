function result = lampertiTransform(x,theta,model)
%LAMPERTITRANSFORM Apply the Lamperti transform for sigma(x)=tau*x^gamma.
%
%   RESULT = LAMPERTITRANSFORM(X,THETA,MODEL)
%
% PURPOSE
%   Converts a one-dimensional Ito SDE
%       dX_t = b(X_t,theta) dt + sigma(X_t,theta) dW_t,
%       sigma(x,theta) = tau*x^gamma,
%   into a process Y=g(X) with unit diffusion. For positive x,
%       gamma ~= 1: g(x) = x^(1-gamma)/(tau*(1-gamma)),
%       gamma == 1: g(x) = log(x)/tau.
%
%   Ito's formula gives transformed drift
%       mu_Y(x,theta) = b(x,theta)/sigma(x,theta)
%                       - 0.5*d sigma(x,theta)/dx.
%
% INPUTS
%   x       Positive, finite numeric array. Output arrays preserve its shape.
%   theta   Finite real parameter vector in model.parameter_names order.
%   model   Scalar registry element containing:
%             parameter_names,
%             drift_handle,
%             diffusion_handle,
%             diffusion_derivative_handle,
%             fixed_gamma.
%           The parameter list must contain 'tau'. If fixed_gamma is not
%           finite, it must also contain 'gamma'.
%
% PARAMETER RESTRICTIONS
%   tau must be positive. gamma is required to lie in [1/2,1], matching the
%   diffusion family used in this project. The transform is defined here only
%   for positive states.
%
% OUTPUT
%   result is a scalar structure:
%     x                 original state array
%     y                 uncentered transform g(x)
%     y_centered        numerically stable transform differing by a constant
%     additive_constant y - y_centered for gamma<1
%     mu_y              transformed drift evaluated at x
%     sigma             diffusion coefficient evaluated at x
%     sigma_x           state derivative of diffusion evaluated at x
%     tau, gamma        resolved diffusion parameters
%     is_log_case       true when gamma is numerically equal to one
%     forward           handle for the uncentered forward transform
%     forward_centered  handle for the centered forward transform
%     inverse           handle for the uncentered inverse transform
%     inverse_centered  handle for the centered inverse transform
%
% CENTERED FORM
%   For gamma<1, the centered primitive is
%       (x^(1-gamma)-1)/(tau*(1-gamma)).
%   It is computed with expm1((1-gamma)*log(x)) for improved accuracy when
%   gamma is close to one or x is close to one. Adding a constant to a
%   Lamperti primitive does not change increments or transformed dynamics.
%
% EXAMPLE
%   lt = lampertiTransform([1;2;3],theta,model);
%   xRecovered = lt.inverse(lt.y);
%
% USED BY
%   negLogLikLogDomain and negLogLikAitSahalia.

    validateattributes(x,{'numeric'},{'real','finite','positive'},mfilename,'x');
    validateattributes(theta,{'numeric'},{'vector','real','finite'},mfilename,'theta');
    assert(isstruct(model) && isscalar(model), ...
        'lampertiTransform:badModel','model must be one registry element.');
    required={'parameter_names','drift_handle','diffusion_handle', ...
        'diffusion_derivative_handle','fixed_gamma'};
    assert(all(isfield(model,required)),'lampertiTransform:badModel', ...
        'The registry element lacks required fields.');
% --- Resolve tau and gamma from the registry's parameter convention.
    theta=double(theta(:).');
    tauIndex=find(strcmp(model.parameter_names,'tau'),1);
    assert(~isempty(tauIndex) && tauIndex<=numel(theta), ...
        'lampertiTransform:missingTau','theta must contain tau.');
    tau=theta(tauIndex);
    assert(tau>0,'lampertiTransform:badTau','tau must be positive.');
    if isfinite(model.fixed_gamma)
        gamma=model.fixed_gamma;
    else
        gammaIndex=find(strcmp(model.parameter_names,'gamma'),1);
        assert(~isempty(gammaIndex) && gammaIndex<=numel(theta), ...
            'lampertiTransform:missingGamma','Layer 3 theta must contain gamma.');
        gamma=theta(gammaIndex);
    end
    assert(gamma>=0.5 && gamma<=1,'lampertiTransform:badGamma', ...
        'gamma must lie in [1/2,1].');

% --- Evaluate the transform and its Ito-corrected drift.
    x=double(x);
    isLog=abs(gamma-1)<=10*eps(max(1,abs(gamma)));
    if isLog
        y=log(x)./tau;
        yCentered=y;
        additiveConstant=0;
    else
        q=1-gamma;
        y=x.^q./(tau.*q);
        yCentered=expm1(q.*log(x))./(tau.*q);
        additiveConstant=1/(tau*q);
    end
    sigma=model.diffusion_handle(x,theta);
    sigmaX=model.diffusion_derivative_handle(x,theta);
    drift=model.drift_handle(x,theta);
    muY=drift./sigma-0.5.*sigmaX;
    assert(all(isfinite(muY),'all'),'lampertiTransform:nonfiniteDrift', ...
        'The transformed drift is nonfinite at a positive state.');

% --- Return values plus reusable forward and inverse function handles.
    result=struct();
    result.x=x;
    result.y=y;
    result.y_centered=yCentered;
    result.additive_constant=additiveConstant;
    result.mu_y=muY;
    result.sigma=sigma;
    result.sigma_x=sigmaX;
    result.tau=tau;
    result.gamma=gamma;
    result.is_log_case=isLog;
    result.forward=@(z) forwardTransform(z,tau,gamma,false);
    result.forward_centered=@(z) forwardTransform(z,tau,gamma,true);
    result.inverse=@(z) inverseTransform(z,tau,gamma,false);
    result.inverse_centered=@(z) inverseTransform(z,tau,gamma,true);
end

function y=forwardTransform(x,tau,gamma,centered)
    validateattributes(x,{'numeric'},{'real','finite','positive'});
    if abs(gamma-1)<=10*eps(max(1,abs(gamma)))
        y=log(x)./tau;
    else
        q=1-gamma;
        if centered
            y=expm1(q.*log(x))./(tau.*q);
        else
            y=x.^q./(tau.*q);
        end
    end
end

function x=inverseTransform(y,tau,gamma,centered)
    validateattributes(y,{'numeric'},{'real','finite'});
    if abs(gamma-1)<=10*eps(max(1,abs(gamma)))
        x=exp(tau.*y);
    else
        q=1-gamma;
        if centered, base=1+tau.*q.*y; else, base=tau.*q.*y; end
        assert(all(base>0,'all'),'lampertiTransform:inverseDomain', ...
            'The transformed value lies outside the inverse domain.');
        x=base.^(1/q);
    end
end
