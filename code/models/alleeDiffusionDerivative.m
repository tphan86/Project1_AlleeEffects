function sigma_x = alleeDiffusionDerivative(x, theta, model_id, gammaMode)
%ALLEEDIFFUSIONDERIVATIVE Evaluate tau*gamma*x^(gamma-1).
%
% The three-argument call infers free gamma from theta and otherwise defaults
% to Layer 1. Pass a gamma mode explicitly, or use a registry handle, for
% Layer 2. At x=0 the derivative is tau for gamma=1 and +Inf for gamma<1;
% the latter is the true singular right derivative and is never evaluated by
% applying a numerical floor silently.

    if nargin < 4 || isempty(gammaMode), gammaMode = 'auto'; end
    id = canonicalModelId(model_id);
    validateattributes(x,{'numeric'},{'real','finite','nonnegative'},mfilename,'x');
    [tau,gamma] = noiseParameters(theta,id,gammaMode);

    sigma_x = nan(size(x));
    positive = x>0;
    sigma_x(positive) = tau.*gamma.*x(positive).^(gamma-1);
    if gamma==1
        sigma_x(~positive) = tau;
    else
        sigma_x(~positive) = Inf;
    end
end

function [tau,gamma] = noiseParameters(theta,id,gammaMode)
    validateattributes(theta,{'numeric'},{'vector','real','finite'},mfilename,'theta');
    theta = double(theta(:).');
    nDrift = [1,2,2,2,3,3,3,3,4,4];
    nDrift = nDrift(str2double(id(2:3)));
    mode = canonicalGammaMode(gammaMode);

    switch mode
        case 'auto'
            if numel(theta)==nDrift+2
                tau = theta(nDrift+1); gamma = theta(nDrift+2);
            elseif numel(theta)==nDrift+1
                tau = theta(nDrift+1); gamma = 1;
            else
                error('alleeDiffusionDerivative:badThetaLength', ...
                    '%s expects drift parameters plus tau and optional gamma.',id);
            end
        case 'fixed_1'
            assert(numel(theta)==nDrift+1, ...
                'alleeDiffusionDerivative:badThetaLength', ...
                'Layer 1 theta must contain drift parameters followed by tau.');
            tau = theta(nDrift+1); gamma = 1;
        case 'fixed_half'
            assert(numel(theta)==nDrift+1, ...
                'alleeDiffusionDerivative:badThetaLength', ...
                'Layer 2 theta must contain drift parameters followed by tau.');
            tau = theta(nDrift+1); gamma = 0.5;
        case 'estimated'
            assert(numel(theta)==nDrift+2, ...
                'alleeDiffusionDerivative:badThetaLength', ...
                'Layer 3 theta must end with tau,gamma.');
            tau = theta(nDrift+1); gamma = theta(nDrift+2);
    end
    assert(tau>0,'alleeDiffusionDerivative:badTau','tau must be strictly positive.');
    assert(gamma>=0.5 && gamma<=1,'alleeDiffusionDerivative:badGamma', ...
        'gamma must lie in [1/2,1].');
end

function id = canonicalModelId(value)
    id = upper(char(string(value)));
    assert(isscalar(string(value)) && any(strcmp(id,compose('M%02d',1:10))), ...
        'alleeDiffusionDerivative:badModel','model_id must be M01,...,M10.');
end

function mode = canonicalGammaMode(value)
    key = lower(strrep(strrep(char(string(value)),'-','_'),' ',''));
    switch key
        case 'auto'
            mode = 'auto';
        case {'layer1','fixed_1','fixed1','environmental','1'}
            mode = 'fixed_1';
        case {'layer2','fixed_half','fixedhalf','demographic','1/2','0.5'}
            mode = 'fixed_half';
        case {'layer3','estimated','estimate','free'}
            mode = 'estimated';
        otherwise
            error('alleeDiffusionDerivative:badGammaMode', ...
                'gammaMode must select layer1, layer2, layer3, or auto.');
    end
end
