function b = alleeDrift(x, theta, model_id, logisticParameterization)
%ALLEEDRIFT Evaluate one of the ten Phase 2 drift structures.
%
% b = alleeDrift(x,theta,model_id) is the canonical interface and uses c in
% every logistic model. theta contains the model's drift parameters followed
% by tau and, in Layer 3, gamma; the noise parameters are ignored here.
%
% b = alleeDrift(...,'K') is the comparison-only direct-K switch used by
% getModelRegistry. The state domain is x>=0 and b(0) is exactly zero.

    if nargin < 4 || isempty(logisticParameterization)
        logisticParameterization = 'c';
    end
    id = canonicalModelId(model_id);
    logisticParameterization = canonicalLogisticMode(logisticParameterization);
    validateState(x);
    theta = validateTheta(theta,id);

    r = theta(1);
    assert(r > 0,'alleeDrift:badR','r must be strictly positive.');
    growth = growthBackbone(x,theta,id,logisticParameterization);
    h = alleeFactor(x,theta,id);
    b = growth .* h;
    b(x == 0) = 0;
end

function g = growthBackbone(x,theta,id,mode)
    if ismember(id,{'M02','M07','M08','M09','M10'})
        density = theta(2);
        if strcmp(mode,'c')
            assert(density >= 0,'alleeDrift:badC','c must be nonnegative.');
            c = density;
        else
            assert(density > 0,'alleeDrift:badK','K must be strictly positive.');
            c = theta(1)/density;
        end
        g = x .* (theta(1) - c.*x);
    else
        g = theta(1).*x;
    end
end

function h = alleeFactor(x,theta,id)
    switch id
        case {'M01','M02'}
            h = ones(size(x));
        case 'M03'
            A = theta(2); requireNonnegative(A,'A'); h = x-A;
        case 'M04'
            a = theta(2); requirePositive(a,'a'); h = x./(x+a);
        case 'M05'
            A = theta(2); a = theta(3); requirePositive(a,'a');
            h = (x-A)./(x+a);
        case 'M06'
            A1 = theta(2); A2 = theta(3); requireOrderedHyper(A1,A2);
            h = (A1.*x-1).*(A2.*x-1);
        case 'M07'
            A = theta(3); requireNonnegative(A,'A'); h = x-A;
        case 'M08'
            a = theta(3); requirePositive(a,'a'); h = x./(x+a);
        case 'M09'
            A = theta(3); a = theta(4); requirePositive(a,'a');
            h = (x-A)./(x+a);
        case 'M10'
            A1 = theta(3); A2 = theta(4); requireOrderedHyper(A1,A2);
            h = (A1.*x-1).*(A2.*x-1);
    end
end

function theta = validateTheta(theta,id)
    validateattributes(theta,{'numeric'},{'vector','real','finite'},mfilename,'theta');
    theta = double(theta(:).');
    nDrift = driftParameterCount(id);
    assert(numel(theta)==nDrift+1 || numel(theta)==nDrift+2, ...
        'alleeDrift:badThetaLength', ...
        '%s expects %d drift parameters plus tau and optional gamma.',id,nDrift);
end

function n = driftParameterCount(id)
    counts = [1,2,2,2,3,3,3,3,4,4];
    n = counts(str2double(id(2:3)));
end

function id = canonicalModelId(value)
    id = upper(char(string(value)));
    valid = compose('M%02d',1:10);
    assert(isscalar(string(value)) && any(strcmp(id,valid)), ...
        'alleeDrift:badModel','model_id must be M01,...,M10.');
end

function mode = canonicalLogisticMode(value)
    key = lower(strrep(strrep(char(string(value)),'-','_'),' ',''));
    if ismember(key,{'c','density','density_dependence','densitydependence'})
        mode = 'c';
    elseif ismember(key,{'k','direct_k','carrying_capacity','carryingcapacity'})
        mode = 'K';
    else
        error('alleeDrift:badLogisticMode', ...
            'Logistic parameterization must be ''c'' or ''K''.');
    end
end

function validateState(x)
    validateattributes(x,{'numeric'},{'real','finite','nonnegative'},mfilename,'x');
end

function requirePositive(value,name)
    assert(value>0,'alleeDrift:badParameter','%s must be strictly positive.',name);
end

function requireNonnegative(value,name)
    assert(value>=0,'alleeDrift:badParameter','%s must be nonnegative.',name);
end

function requireOrderedHyper(A1,A2)
    assert(A1>0 && A2>0 && A1<A2,'alleeDrift:badHyperOrder', ...
        'Hyper models require 0 < A1 < A2.');
end
