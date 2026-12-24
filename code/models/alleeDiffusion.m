function sigma = alleeDiffusion(x, theta, model_id, gammaMode)
%ALLEEDIFFUSION Evaluate sigma(x)=tau*x^gamma for the three analysis layers.
%
% sigma = alleeDiffusion(x,theta,model_id) uses gamma from theta when theta
% includes it (Layer 3); otherwise it defaults to gamma=1 (Layer 1).
% Registry handles should be used for unambiguous fixed-gamma calculations.
%
% sigma = alleeDiffusion(...,gammaMode) accepts 'layer1'/'fixed_1',
% 'layer2'/'fixed_half', or 'layer3'/'estimated'. The state domain is x>=0
% and sigma(0)=0 is assigned exactly for every gamma>0.

    if nargin < 4 || isempty(gammaMode), gammaMode = 'auto'; end
    id = canonicalModelId(model_id);
    validateattributes(x,{'numeric'},{'real','finite','nonnegative'},mfilename,'x');
    [tau,gamma] = noiseParameters(theta,id,gammaMode);
    sigma = tau.*x.^gamma;
    sigma(x==0) = 0;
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
                error('alleeDiffusion:badThetaLength', ...
                    '%s expects drift parameters plus tau and optional gamma.',id);
            end
        case 'fixed_1'
            assert(numel(theta)==nDrift+1,'alleeDiffusion:badThetaLength', ...
                'Layer 1 theta must contain drift parameters followed by tau.');
            tau = theta(nDrift+1); gamma = 1;
        case 'fixed_half'
            assert(numel(theta)==nDrift+1,'alleeDiffusion:badThetaLength', ...
                'Layer 2 theta must contain drift parameters followed by tau.');
            tau = theta(nDrift+1); gamma = 0.5;
        case 'estimated'
            assert(numel(theta)==nDrift+2,'alleeDiffusion:badThetaLength', ...
                'Layer 3 theta must end with tau,gamma.');
            tau = theta(nDrift+1); gamma = theta(nDrift+2);
    end
    assert(tau>0,'alleeDiffusion:badTau','tau must be strictly positive.');
    assert(gamma>=0.5 && gamma<=1,'alleeDiffusion:badGamma', ...
        'gamma must lie in [1/2,1].');
end

function id = canonicalModelId(value)
    id = upper(char(string(value)));
    assert(isscalar(string(value)) && any(strcmp(id,compose('M%02d',1:10))), ...
        'alleeDiffusion:badModel','model_id must be M01,...,M10.');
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
            error('alleeDiffusion:badGammaMode', ...
                'gammaMode must select layer1, layer2, layer3, or auto.');
    end
end
