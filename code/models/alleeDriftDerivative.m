function bx = alleeDriftDerivative(x, theta, model_id, logisticParameterization)
%ALLEEDRIFTDERIVATIVE Analytic state derivative of alleeDrift.
%
% bx = alleeDriftDerivative(x,theta,model_id) uses the canonical c=r/K
% parameterization. An optional fourth argument 'K' enables the registry's
% comparison-only direct-K mode. The implementation uses b_x=G_x*h+G*h_x.

    if nargin < 4 || isempty(logisticParameterization)
        logisticParameterization = 'c';
    end
    id = canonicalModelId(model_id);
    logisticParameterization = canonicalLogisticMode(logisticParameterization);
    validateattributes(x,{'numeric'},{'real','finite','nonnegative'},mfilename,'x');
    theta = validateTheta(theta,id);
    r = theta(1);
    assert(r>0,'alleeDriftDerivative:badR','r must be strictly positive.');

    if ismember(id,{'M02','M07','M08','M09','M10'})
        density = theta(2);
        if strcmp(logisticParameterization,'c')
            assert(density>=0,'alleeDriftDerivative:badC','c must be nonnegative.');
            c = density;
        else
            assert(density>0,'alleeDriftDerivative:badK','K must be strictly positive.');
            c = r/density;
        end
        g = x.*(r-c.*x);
        gx = r-2.*c.*x;
    else
        g = r.*x;
        gx = r.*ones(size(x));
    end

    [h,hx] = factorAndDerivative(x,theta,id);
    bx = gx.*h + g.*hx;
end

function [h,hx] = factorAndDerivative(x,theta,id)
    switch id
        case {'M01','M02'}
            h = ones(size(x)); hx = zeros(size(x));
        case 'M03'
            A = theta(2); requireNonnegative(A,'A');
            h = x-A; hx = ones(size(x));
        case 'M04'
            a = theta(2); requirePositive(a,'a');
            h = x./(x+a); hx = a./(x+a).^2;
        case 'M05'
            A = theta(2); a = theta(3); requirePositive(a,'a');
            h = (x-A)./(x+a); hx = (a+A)./(x+a).^2;
        case 'M06'
            A1 = theta(2); A2 = theta(3); requireOrderedHyper(A1,A2);
            h = (A1.*x-1).*(A2.*x-1);
            hx = A1.*(A2.*x-1) + A2.*(A1.*x-1);
        case 'M07'
            A = theta(3); requireNonnegative(A,'A');
            h = x-A; hx = ones(size(x));
        case 'M08'
            a = theta(3); requirePositive(a,'a');
            h = x./(x+a); hx = a./(x+a).^2;
        case 'M09'
            A = theta(3); a = theta(4); requirePositive(a,'a');
            h = (x-A)./(x+a); hx = (a+A)./(x+a).^2;
        case 'M10'
            A1 = theta(3); A2 = theta(4); requireOrderedHyper(A1,A2);
            h = (A1.*x-1).*(A2.*x-1);
            hx = A1.*(A2.*x-1) + A2.*(A1.*x-1);
    end
end

function theta = validateTheta(theta,id)
    validateattributes(theta,{'numeric'},{'vector','real','finite'},mfilename,'theta');
    theta = double(theta(:).');
    nDrift = [1,2,2,2,3,3,3,3,4,4];
    nDrift = nDrift(str2double(id(2:3)));
    assert(numel(theta)==nDrift+1 || numel(theta)==nDrift+2, ...
        'alleeDriftDerivative:badThetaLength', ...
        '%s expects %d drift parameters plus tau and optional gamma.',id,nDrift);
end

function id = canonicalModelId(value)
    id = upper(char(string(value)));
    assert(isscalar(string(value)) && any(strcmp(id,compose('M%02d',1:10))), ...
        'alleeDriftDerivative:badModel','model_id must be M01,...,M10.');
end

function mode = canonicalLogisticMode(value)
    key = lower(strrep(strrep(char(string(value)),'-','_'),' ',''));
    if ismember(key,{'c','density','density_dependence','densitydependence'})
        mode = 'c';
    elseif ismember(key,{'k','direct_k','carrying_capacity','carryingcapacity'})
        mode = 'K';
    else
        error('alleeDriftDerivative:badLogisticMode', ...
            'Logistic parameterization must be ''c'' or ''K''.');
    end
end

function requirePositive(value,name)
    assert(value>0,'alleeDriftDerivative:badParameter', ...
        '%s must be strictly positive.',name);
end

function requireNonnegative(value,name)
    assert(value>=0,'alleeDriftDerivative:badParameter', ...
        '%s must be nonnegative.',name);
end

function requireOrderedHyper(A1,A2)
    assert(A1>0 && A2>0 && A1<A2,'alleeDriftDerivative:badHyperOrder', ...
        'Hyper models require 0 < A1 < A2.');
end
