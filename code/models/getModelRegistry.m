function models = getModelRegistry(gammaMode, logisticParameterization)
%GETMODELREGISTRY Registry for the Phase 2 two-by-five SDE drift grid.
%
% models = getModelRegistry() returns the Layer 3 registry: gamma is an
% estimated entry of theta constrained to [1/2,1], and every logistic model
% is parameterized by the density-dependence coefficient c=r/K.
%
% models = getModelRegistry(gammaMode) selects one of:
%   'layer1' or 'fixed_1'    gamma = 1
%   'layer2' or 'fixed_half' gamma = 1/2
%   'layer3' or 'estimated'  gamma is included in theta
%
% models = getModelRegistry(gammaMode,'K') activates a comparison-only
% direct-K parameterization for logistic models. The default and scientific
% reporting parameterization is 'c'. Registry handles close over both modes.
%
% Parameter order is [drift parameters, tau] in Layers 1 and 2 and
% [drift parameters, tau, gamma] in Layer 3. Fixed gamma is not counted as a
% fitted parameter. K=r/c is derived when c>0 and is Inf when c=0.

    if nargin < 1 || isempty(gammaMode), gammaMode = 'estimated'; end
    if nargin < 2 || isempty(logisticParameterization)
        logisticParameterization = 'c';
    end
    gammaMode = canonicalGammaMode(gammaMode);
    logisticParameterization = canonicalLogisticMode(logisticParameterization);

    ids = {'M01','M02','M03','M04','M05','M06','M07','M08','M09','M10'};
    names = { ...
        'Exponential growth, no Allee effect', ...
        'Logistic growth, no Allee effect', ...
        'Exponential growth + strong Allee effect', ...
        'Exponential growth + weak Allee effect', ...
        'Exponential growth + strong-weak Allee effect', ...
        'Exponential growth + hyper Allee effect', ...
        'Logistic growth + strong Allee effect', ...
        'Logistic growth + weak Allee effect', ...
        'Logistic growth + strong-weak Allee effect', ...
        'Logistic growth + hyper Allee effect'};
    growth = {'exponential','logistic','exponential','exponential', ...
        'exponential','exponential','logistic','logistic','logistic','logistic'};
    allee = {'none','none','strong','weak','strong_weak','hyper', ...
        'strong','weak','strong_weak','hyper'};

    template = struct( ...
        'model_id',[],'model_name',[],'growth_type',[],'allee_type',[], ...
        'parameter_names',[],'parameter_constraints',[], ...
        'lower_bounds',[],'upper_bounds',[],'default_initial_guess',[], ...
        'drift_handle',[],'diffusion_handle',[], ...
        'drift_derivative_handle',[],'diffusion_derivative_handle',[], ...
        'number_of_parameters',[],'gamma_mode',[],'notes',[], ...
        'fixed_gamma',[],'gamma_constraint',[], ...
        'logistic_parameterization',[],'derived_parameters',[]);
    models = repmat(template,1,10);

    for k = 1:10
        id = ids{k};
        [p,con,lb,ub,x0,modelNotes] = driftDefinition(id,logisticParameterization);
        [p,con,lb,ub,x0,fixedGamma,gammaConstraint] = ...
            appendNoiseParameters(p,con,lb,ub,x0,gammaMode);

        [bh,sh,bxh,sxh] = makeHandles(id,gammaMode,logisticParameterization);
        if strcmp(growth{k},'logistic')
            if strcmp(logisticParameterization,'c')
                derived = {'K = r/c for c>0; K = Inf when c=0'};
            else
                derived = {'c = r/K (direct-K mode is comparison only)'};
            end
        else
            derived = {};
        end

        sharedNotes = ['State domain x>=0; b(0)=sigma(0)=0. Euler-Maruyama can ', ...
            'produce negative proposals and requires an explicit boundary rule. ', ...
            'Fixed-gamma handles must be used through their matching registry.'];
        models(k).model_id = id;
        models(k).model_name = names{k};
        models(k).growth_type = growth{k};
        models(k).allee_type = allee{k};
        models(k).parameter_names = p;
        models(k).parameter_constraints = con;
        models(k).lower_bounds = lb;
        models(k).upper_bounds = ub;
        models(k).default_initial_guess = x0;
        models(k).drift_handle = bh;
        models(k).diffusion_handle = sh;
        models(k).drift_derivative_handle = bxh;
        models(k).diffusion_derivative_handle = sxh;
        models(k).number_of_parameters = numel(p);
        models(k).gamma_mode = gammaMode;
        models(k).notes = [modelNotes ' ' sharedNotes];
        models(k).fixed_gamma = fixedGamma;
        models(k).gamma_constraint = gammaConstraint;
        models(k).logistic_parameterization = logisticParameterization;
        models(k).derived_parameters = derived;
    end
end

function [p,con,lb,ub,x0,fixedGamma,gammaConstraint] = ...
        appendNoiseParameters(p,con,lb,ub,x0,gammaMode)
    p = [p,{'tau'}];
    con = [con,{'tau > 0'}];
    lb = [lb,1e-10];
    ub = [ub,10];
    x0 = [x0,0.05];
    switch gammaMode
        case 'fixed_1'
            fixedGamma = 1;
            gammaConstraint = 'gamma = 1 (fixed; not fitted and not in theta)';
        case 'fixed_half'
            fixedGamma = 0.5;
            gammaConstraint = 'gamma = 1/2 (fixed; not fitted and not in theta)';
        case 'estimated'
            fixedGamma = NaN;
            gammaConstraint = '1/2 <= gamma <= 1 (fitted)';
            p = [p,{'gamma'}];
            con = [con,{'1/2 <= gamma <= 1'}];
            lb = [lb,0.5];
            ub = [ub,1];
            x0 = [x0,0.6];
    end
end

function [p,con,lb,ub,x0,notes] = driftDefinition(id,logisticMode)
    rBounds = [1e-10,10];
    cBounds = [0,10];
    KBounds = [1e-6,1e8];
    strongABounds = [0,600];
    signedABounds = [-600,600];
    aBounds = [1e-6,600];
    hyperBounds = [1e-6,10];

    if strcmp(logisticMode,'c')
        densityName = 'c'; densityConstraint = 'c >= 0; K=r/c is derived';
        densityBounds = cBounds;
    else
        densityName = 'K'; densityConstraint = 'K > 0; direct-K comparison only';
        densityBounds = KBounds;
    end

    switch id
        case 'M01'
            p = {'r'}; con = {'r > 0'};
            lb = rBounds(1); ub = rBounds(2); x0 = 0.01;
            notes = 'Density-independent exponential null drift.';
        case 'M02'
            p = {'r',densityName}; con = {'r > 0',densityConstraint};
            lb = [rBounds(1),densityBounds(1)];
            ub = [rBounds(2),densityBounds(2)];
            x0 = [0.01,densityGuess(logisticMode,0.01)];
            notes = ['Crowding without an Allee factor. c and r may be ', ...
                'correlated; profile c and derive K.'];
        case 'M03'
            p = {'r','A'}; con = {'r > 0','A >= 0'};
            lb = [rBounds(1),strongABounds(1)];
            ub = [rBounds(2),strongABounds(2)]; x0 = [1e-4,2];
            notes = ['Strong threshold. Quadratic positive large-state drift ', ...
                'can grow rapidly or explode.'];
        case 'M04'
            p = {'r','a'}; con = {'r > 0','a > 0'};
            lb = [rBounds(1),aBounds(1)]; ub = [rBounds(2),aBounds(2)];
            x0 = [0.01,5];
            notes = 'Weak low-density slowing with no positive extinction threshold.';
        case 'M05'
            p = {'r','A','a'};
            con = {'r > 0','A signed (allowed only in strong-weak models)','a > 0'};
            lb = [rBounds(1),signedABounds(1),aBounds(1)];
            ub = [rBounds(2),signedABounds(2),aBounds(2)]; x0 = [0.01,1,5];
            notes = ['A and a can form an identifiability ridge. A>0 is strong; ', ...
                'A=0 is weak; negative A requires biological interpretation.'];
        case 'M06'
            p = {'r','A1','A2'};
            con = {'r > 0','A1 > 0','A2 > A1 > 0'};
            lb = [rBounds(1),hyperBounds(1),hyperBounds(1)];
            ub = [rBounds(2),hyperBounds(2),hyperBounds(2)]; x0 = [1e-5,0.005,0.05];
            notes = ['Exploratory two-threshold drift. Cubic large-state growth ', ...
                'can be explosive; A1 and A2 have a label/ridge problem.'];
        case 'M07'
            p = {'r',densityName,'A'};
            con = {'r > 0',densityConstraint,strongConstraint(logisticMode)};
            lb = [rBounds(1),densityBounds(1),strongABounds(1)];
            ub = [rBounds(2),densityBounds(2),strongABounds(2)];
            x0 = [1e-4,densityGuess(logisticMode,1e-4),2];
            notes = ['Strong threshold plus crowding. Cubic drift can be stiff; ', ...
                'c and A may form an identifiability ridge.'];
        case 'M08'
            p = {'r',densityName,'a'};
            con = {'r > 0',densityConstraint,'a > 0'};
            lb = [rBounds(1),densityBounds(1),aBounds(1)];
            ub = [rBounds(2),densityBounds(2),aBounds(2)];
            x0 = [0.01,densityGuess(logisticMode,0.01),5];
            notes = 'Weak low-density slowing plus crowding; c and a may be correlated.';
        case 'M09'
            p = {'r',densityName,'A','a'};
            con = {'r > 0',densityConstraint, ...
                'A signed (allowed only in strong-weak models)','a > 0'};
            lb = [rBounds(1),densityBounds(1),signedABounds(1),aBounds(1)];
            ub = [rBounds(2),densityBounds(2),signedABounds(2),aBounds(2)];
            x0 = [0.01,densityGuess(logisticMode,0.01),1,5];
            notes = ['Flexible strong-weak model. Expect ridges among c, A, and a; ', ...
                'profile all three.'];
        case 'M10'
            p = {'r',densityName,'A1','A2'};
            con = {'r > 0',densityConstraint,'A1 > 0','A2 > A1 > 0'};
            lb = [rBounds(1),densityBounds(1),hyperBounds(1),hyperBounds(1)];
            ub = [rBounds(2),densityBounds(2),hyperBounds(2),hyperBounds(2)];
            x0 = [1e-5,densityGuess(logisticMode,1e-5),0.005,0.05];
            notes = ['Quartic drift can be stiff outside the biological range. ', ...
                'Expect c-Allee and A1-A2 identifiability ridges.'];
        otherwise
            error('getModelRegistry:badModel','Unknown model id %s.',id);
    end
end

function value = densityGuess(mode,r)
    if strcmp(mode,'c'), value = r/1000; else, value = 1000; end
end

function value = strongConstraint(mode)
    if strcmp(mode,'c')
        value = 'A >= 0 and, when c>0, A < K=r/c';
    else
        value = 'A >= 0 and A < K';
    end
end

function [bh,sh,bxh,sxh] = makeHandles(id,gammaMode,logisticMode)
    bh = @(x,theta) alleeDrift(x,theta,id,logisticMode);
    sh = @(x,theta) alleeDiffusion(x,theta,id,gammaMode);
    bxh = @(x,theta) alleeDriftDerivative(x,theta,id,logisticMode);
    sxh = @(x,theta) alleeDiffusionDerivative(x,theta,id,gammaMode);
end

function mode = canonicalGammaMode(value)
    key = lower(strrep(strrep(char(string(value)),'-','_'),' ',''));
    switch key
        case {'layer1','fixed_1','fixed1','environmental','1'}
            mode = 'fixed_1';
        case {'layer2','fixed_half','fixedhalf','demographic','1/2','0.5'}
            mode = 'fixed_half';
        case {'layer3','estimated','estimate','free'}
            mode = 'estimated';
        otherwise
            error('getModelRegistry:badGammaMode', ...
                'gammaMode must select layer1, layer2, or layer3/estimated.');
    end
end

function mode = canonicalLogisticMode(value)
    key = lower(strrep(strrep(char(string(value)),'-','_'),' ',''));
    switch key
        case {'c','density','density_dependence','densitydependence'}
            mode = 'c';
        case {'k','direct_k','carrying_capacity','carryingcapacity'}
            mode = 'K';
        otherwise
            error('getModelRegistry:badLogisticMode', ...
                'Logistic parameterization must be ''c'' (primary) or ''K'' (comparison).');
    end
end
