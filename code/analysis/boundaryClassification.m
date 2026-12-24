function result = boundaryClassification(model_id,theta,gamma,xGrid,logisticParameterization)
%BOUNDARYCLASSIFICATION Classify x=0 using scale and speed asymptotics.
%
% result = boundaryClassification(model_id,theta,gamma) returns the analytic
% zero-boundary classification for 1/2 <= gamma <= 1 and numerical scale/speed
% densities on a positive diagnostic grid. theta follows the selected model
% registry and must contain tau (an optional stored gamma is ignored here).
%
% Scale density: s'(x)=exp(-integral 2*b(y)/sigma(y)^2 dy)
% Speed density: m(x)=2/(sigma(x)^2*s'(x))
%
% For gamma<1, s'(x)->constant and m(x)~x^(-2*gamma), giving a finite
% accessibility integral but infinite entrance integral: zero is an exit
% boundary. For gamma=1, zero is natural and cannot be reached in finite time.

    if nargin < 4 || isempty(xGrid), xGrid = logspace(-10,-1,600); end
    if nargin < 5 || isempty(logisticParameterization)
        logisticParameterization = 'c';
    end
    validateattributes(gamma,{'numeric'}, ...
        {'scalar','real','finite','>=',0.5,'<=',1},mfilename,'gamma');
    validateattributes(xGrid,{'numeric'}, ...
        {'vector','real','finite','positive','increasing'},mfilename,'xGrid');
    id = upper(char(string(model_id)));
    assert(any(strcmp(id,compose('M%02d',1:10))), ...
        'boundaryClassification:badModel','model_id must be M01,...,M10.');
    theta = double(theta(:).');
    nDrift = [1,2,2,2,3,3,3,3,4,4];
    nDrift = nDrift(str2double(id(2:3)));
    assert(numel(theta)==nDrift+1 || numel(theta)==nDrift+2, ...
        'boundaryClassification:badThetaLength','theta has an invalid length for %s.',id);
    tau = theta(nDrift+1);
    assert(tau>0,'boundaryClassification:badTau','tau must be positive.');

    mu0 = nearZeroLinearCoefficient(id,theta);
    localLogGrowth = mu0-0.5*tau^2;
    q = 2*mu0/tau^2;

    if gamma < 1
        boundaryType = "exit (absorbing under the specified continuation)";
        attainable = true;
        enterable = false;
        finiteHitStatement = "Attainable from x>0 in finite time with positive " + ...
            "probability; confinement can make eventual absorption certain.";
        scaleAsymptotic = "s'(x) -> finite positive constant";
        speedAsymptotic = "m(x) proportional to x^(-2*gamma)";
    else
        boundaryType = "natural on (0,Inf); a trap only if adjoined at x=0";
        attainable = false;
        enterable = false;
        finiteHitStatement = "Unattainable in finite time from x>0. Negative " + ...
            "local log growth can cause only asymptotic approach to zero.";
        scaleAsymptotic = "s'(x) proportional to x^(-q), q=2*mu0/tau^2";
        speedAsymptotic = "m(x) proportional to x^(q-2)";
    end

    x = double(xGrid(:));
    b = alleeDrift(x,theta,id,logisticParameterization);
    sigmaSquared = tau^2.*x.^(2*gamma);
    ratio = 2.*b./sigmaSquared;
    primitive = cumtrapz(x,ratio);
    logScale = -(primitive-primitive(end));
    logScaleClipped = min(max(logScale,-700),700);
    scaleDensity = exp(logScaleClipped);
    speedDensity = 2./(sigmaSquared.*scaleDensity);
    scaleFunctionFromCutoff = cumtrapz(x,scaleDensity);
    accessibilityIntegrand = scaleFunctionFromCutoff.*speedDensity;
    numericalAccessibilityIntegral = trapz(x,accessibilityIntegrand);

    result = struct();
    result.model_id = id;
    result.gamma = gamma;
    result.tau = tau;
    result.near_zero_linear_coefficient = mu0;
    result.local_log_growth_at_gamma_1 = localLogGrowth;
    result.q_gamma_1 = q;
    result.boundary_type = boundaryType;
    result.attainable_in_finite_time = attainable;
    result.enterable_from_boundary = enterable;
    result.finite_hit_statement = finiteHitStatement;
    result.scale_asymptotic = scaleAsymptotic;
    result.speed_asymptotic = speedAsymptotic;
    result.x_grid = x;
    result.log_scale_density = logScale;
    result.scale_density_clipped = scaleDensity;
    result.speed_density_clipped = speedDensity;
    result.numerical_accessibility_integral_from_cutoff = ...
        numericalAccessibilityIntegral;
    result.numerical_grid_is_diagnostic_only = true;
end

function mu0 = nearZeroLinearCoefficient(id,theta)
    r = theta(1);
    switch id
        case {'M01','M02','M06','M10'}
            mu0 = r;
        case 'M03'
            mu0 = -r*theta(2);
        case {'M04','M08'}
            mu0 = 0;
        case 'M05'
            mu0 = -r*theta(2)/theta(3);
        case 'M07'
            mu0 = -r*theta(3);
        case 'M09'
            mu0 = -r*theta(3)/theta(4);
    end
end
