function result = momentODEs(model_id,theta,gamma,logisticParameterization)
%MOMENTODES Generator-based first and second moment equations.
%
% For dX=b(X)dt+tau*X^gamma dW, Ito's formula gives
%   d E[X^k]/dt = E[k*X^(k-1)*b(X)
%                    + 0.5*k*(k-1)*tau^2*X^(k-2+2*gamma)].
% This function returns numerical generator handles, model-specific equation
% strings, closure metadata, and exact M01 formulas where available.

    if nargin < 4 || isempty(logisticParameterization)
        logisticParameterization = 'c';
    end
    validateattributes(gamma,{'numeric'}, ...
        {'scalar','real','finite','>=',0.5,'<=',1},mfilename,'gamma');
    id = upper(char(string(model_id)));
    assert(any(strcmp(id,compose('M%02d',1:10))), ...
        'momentODEs:badModel','model_id must be M01,...,M10.');
    theta = double(theta(:).');
    nDrift = [1,2,2,2,3,3,3,3,4,4];
    nDrift = nDrift(str2double(id(2:3)));
    assert(numel(theta)==nDrift+1 || numel(theta)==nDrift+2, ...
        'momentODEs:badThetaLength','theta has an invalid length for %s.',id);
    tau = theta(nDrift+1);

    drift = @(x) alleeDrift(x,theta,id,logisticParameterization);
    generatorMoment = @(x,k) k.*x.^(k-1).*drift(x) + ...
        0.5.*k.*(k-1).*tau^2.*x.^(k-2+2*gamma);

    [meanEquation,secondEquation,closure] = equationStrings(id,gamma);
    result = struct();
    result.model_id = id;
    result.gamma = gamma;
    result.tau = tau;
    result.general_moment_equation = ...
        "d E[X^k]/dt = E[k X^(k-1)b(X) + " + ...
        "0.5 k(k-1) tau^2 X^(k-2+2 gamma)]";
    result.mean_equation = meanEquation;
    result.second_raw_moment_equation = secondEquation;
    result.variance_identity = ...
        "d Var(X)/dt = 2 Cov(X,b(X)) + tau^2 E[X^(2 gamma)]";
    result.closure = closure;
    result.generator_moment_handle = generatorMoment;
    result.mean_generator_handle = @(x) generatorMoment(x,1);
    result.second_moment_generator_handle = @(x) generatorMoment(x,2);
    result.has_exact_transition = false;

    if strcmp(id,'M01') && gamma==1
        r = theta(1);
        result.has_exact_transition = true;
        result.transition_family = 'lognormal';
        result.log_mean_handle = @(x0,t) log(x0)+(r-0.5*tau^2).*t;
        result.log_variance_handle = @(t) tau^2.*t;
        result.transition_density_handle = @(y,x0,t) ...
            gbmDensity(y,x0,t,r,tau);
        result.mean_handle = @(x0,t) x0.*exp(r.*t);
        result.variance_handle = @(x0,t) ...
            x0.^2.*exp(2*r.*t).*(exp(tau^2.*t)-1);
        result.raw_moment_handle = @(k,x0,t) ...
            x0.^k.*exp((k*r+0.5*k.*(k-1).*tau^2).*t);
    elseif strcmp(id,'M01') && gamma==0.5
        r = theta(1);
        result.mean_handle = @(x0,t) x0.*exp(r.*t);
        result.second_raw_moment_handle = @(x0,t) ...
            exp(2*r.*t).*(x0.^2 + tau^2.*x0.*(1-exp(-r.*t))./r);
        result.variance_handle = @(x0,t) ...
            tau^2.*x0.*exp(r.*t).*(exp(r.*t)-1)./r;
    end
end

function [meanEq,secondEq,closure] = equationStrings(id,gamma)
    noiseTerm = sprintf('tau^2 E[X^{%.6g}]',2*gamma);
    switch id
        case 'M01'
            meanEq = "m1' = r m1";
            secondEq = "m2' = 2 r m2 + " + noiseTerm;
            if gamma==1
                closure = "closed at every integer order; exact GBM";
            elseif gamma==0.5
                closure = "first two moments close recursively";
            else
                closure = "not closed because a fractional moment enters";
            end
        case 'M02'
            meanEq = "m1' = r m1 - c m2";
            secondEq = "m2' = 2 r m2 - 2 c m3 + " + noiseTerm;
            closure = "not closed (m3 and/or fractional moments enter)";
        case 'M03'
            meanEq = "m1' = r(m2 - A m1)";
            secondEq = "m2' = 2r(m3 - A m2) + " + noiseTerm;
            closure = "not closed; moments may fail beyond explosion";
        case 'M04'
            meanEq = "m1' = r E[X^2/(X+a)]";
            secondEq = "m2' = 2r E[X^3/(X+a)] + " + noiseTerm;
            closure = "not closed (rational expectations)";
        case 'M05'
            meanEq = "m1' = r E[X(X-A)/(X+a)]";
            secondEq = "m2' = 2r E[X^2(X-A)/(X+a)] + " + noiseTerm;
            closure = "not closed (rational expectations)";
        case 'M06'
            meanEq = "m1' = r E[X(A1 X-1)(A2 X-1)]";
            secondEq = "m2' = 2r E[X^2(A1 X-1)(A2 X-1)] + " + noiseTerm;
            closure = "not closed; moments may fail beyond explosion";
        case 'M07'
            meanEq = "m1' = E[X(r-cX)(X-A)]";
            secondEq = "m2' = 2E[X^2(r-cX)(X-A)] + " + noiseTerm;
            closure = "not closed (up to m4 enters)";
        case 'M08'
            meanEq = "m1' = E[X^2(r-cX)/(X+a)]";
            secondEq = "m2' = 2E[X^3(r-cX)/(X+a)] + " + noiseTerm;
            closure = "not closed (rational expectations)";
        case 'M09'
            meanEq = "m1' = E[X(r-cX)(X-A)/(X+a)]";
            secondEq = "m2' = 2E[X^2(r-cX)(X-A)/(X+a)] + " + noiseTerm;
            closure = "not closed (rational expectations)";
        case 'M10'
            meanEq = "m1' = E[X(r-cX)(A1X-1)(A2X-1)]";
            secondEq = "m2' = 2E[X^2(r-cX)(A1X-1)(A2X-1)] + " + noiseTerm;
            closure = "not closed (up to m5 enters)";
    end
end

function density = gbmDensity(y,x0,t,r,tau)
    density = zeros(size(y));
    positive = y>0 & x0>0 & t>0;
    z = y(positive);
    variance = tau^2.*t;
    center = log(x0)+(r-0.5*tau^2).*t;
    density(positive) = exp(-(log(z)-center).^2./(2*variance)) ./ ...
        (z.*sqrt(2*pi*variance));
end
