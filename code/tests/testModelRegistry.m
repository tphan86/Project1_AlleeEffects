function testModelRegistry()
%TESTMODELREGISTRY Numerical and metadata tests for the Phase 2 model grid.
%
% Run from any directory. Only the Phase 2 code/models folder is added.

    thisDir = fileparts(mfilename('fullpath'));
    phase2Root = fullfile(thisDir,'..','..');
    modelsDir = fullfile(phase2Root,'code','models');
    addpath(modelsDir);

    ids = compose('M%02d',1:10);
    modes = {'layer1','layer2','layer3'};
    requiredFields = {'model_id','model_name','growth_type','allee_type', ...
        'parameter_names','parameter_constraints','lower_bounds','upper_bounds', ...
        'default_initial_guess','drift_handle','diffusion_handle', ...
        'drift_derivative_handle','diffusion_derivative_handle', ...
        'number_of_parameters','gamma_mode','notes'};
    x = [0.25,0.7,1,2.5,7,25,80];
    expectedGrowth = {'exponential','logistic','exponential','exponential', ...
        'exponential','exponential','logistic','logistic','logistic','logistic'};
    expectedAllee = {'none','none','strong','weak','strong_weak','hyper', ...
        'strong','weak','strong_weak','hyper'};

    fprintf('=== Phase 2 model registry tests ===\n');
    for q = 1:numel(modes)
        registry = getModelRegistry(modes{q});
        assert(numel(registry)==10,'Registry must contain exactly ten models.');
        assert(isequal(string({registry.model_id}),ids), ...
            'Model IDs must be exactly M01,...,M10 in order.');
        assert(numel(unique({registry.model_id}))==10,'Model IDs must be unique.');
        assert(isequal({registry.growth_type},expectedGrowth));
        assert(isequal({registry.allee_type},expectedAllee));
        assert(all(isfield(registry,requiredFields)),'A required registry field is missing.');

        for j = 1:10
            m = registry(j);
            theta = m.default_initial_guess;
            k = m.number_of_parameters;
            assert(iscell(m.parameter_names) && numel(m.parameter_names)==k);
            assert(iscell(m.parameter_constraints) && ...
                numel(m.parameter_constraints)==k && all(~cellfun(@isempty,m.parameter_constraints)));
            assert(numel(m.lower_bounds)==k && numel(m.upper_bounds)==k);
            assert(numel(theta)==k && all(isfinite(theta)));
            assert(all(m.lower_bounds<=theta) && all(theta<=m.upper_bounds));
            assert(all(m.lower_bounds<=m.upper_bounds));
            assert(~isempty(m.notes) && ~isempty(m.gamma_mode));

            b0 = m.drift_handle(0,theta);
            s0 = m.diffusion_handle(0,theta);
            assert(b0==0,'%s must satisfy b(0)=0.',m.model_id);
            assert(s0==0,'%s must satisfy sigma(0)=0.',m.model_id);

            b = m.drift_handle(x,theta);
            sigma = m.diffusion_handle(x,theta);
            assert(isequal(size(b),size(x)) && all(isfinite(b)));
            assert(isequal(size(sigma),size(x)) && all(isfinite(sigma)));
            if strcmp(m.gamma_mode,'fixed_1')
                expectedGamma = 1;
            elseif strcmp(m.gamma_mode,'fixed_half')
                expectedGamma = 0.5;
            else
                expectedGamma = theta(end);
            end
            tauValue = theta(strcmp(m.parameter_names,'tau'));
            assert(relClose(sigma,tauValue.*x.^expectedGamma,1e-13,1e-13));

            driftFD = centralDifference(@(z)m.drift_handle(z,theta),x);
            driftExact = m.drift_derivative_handle(x,theta);
            assert(relClose(driftExact,driftFD,2e-5,2e-8), ...
                '%s drift derivative failed finite-difference validation.',m.model_id);

            sigmaFD = centralDifference(@(z)m.diffusion_handle(z,theta),x);
            sigmaExact = m.diffusion_derivative_handle(x,theta);
            assert(relClose(sigmaExact,sigmaFD,2e-6,2e-8), ...
                '%s diffusion derivative failed finite-difference validation.',m.model_id);

            assert(relClose(b,alleeDrift(x,theta,m.model_id),1e-13,1e-13));
            if strcmp(m.gamma_mode,'fixed_half')
                sigmaDispatch = alleeDiffusion(x,theta,m.model_id,'layer2');
            else
                sigmaDispatch = alleeDiffusion(x,theta,m.model_id);
            end
            assert(relClose(sigma,sigmaDispatch,1e-13,1e-13));
        end
        fprintf('  %s: 10/10 models passed metadata, boundary, and derivative checks.\n', ...
            modes{q});
    end

    testCanonicalParameterOrder();
    testClosedFormGrid(x);
    testGammaBoundaryBehavior();
    testDirectKEquivalence(x);
    testNestingIdentities(x);
    fprintf('ALL MODEL REGISTRY TESTS PASSED.\n');
end

function testCanonicalParameterOrder()
    registry = getModelRegistry('layer3','c');
    expected = { ...
        {'r','tau','gamma'}, ...
        {'r','c','tau','gamma'}, ...
        {'r','A','tau','gamma'}, ...
        {'r','a','tau','gamma'}, ...
        {'r','A','a','tau','gamma'}, ...
        {'r','A1','A2','tau','gamma'}, ...
        {'r','c','A','tau','gamma'}, ...
        {'r','c','a','tau','gamma'}, ...
        {'r','c','A','a','tau','gamma'}, ...
        {'r','c','A1','A2','tau','gamma'}};
    for j = 1:10
        assert(isequal(registry(j).parameter_names,expected{j}), ...
            '%s has an incorrect canonical parameter order.',registry(j).model_id);
    end
end

function testClosedFormGrid(x)
    r = 0.003; c = 2e-5; A = 1.5; a = 4;
    A1 = 0.004; A2 = 0.03; tau = 0.07; gamma = 0.73;
    theta = { ...
        [r,tau,gamma], ...
        [r,c,tau,gamma], ...
        [r,A,tau,gamma], ...
        [r,a,tau,gamma], ...
        [r,A,a,tau,gamma], ...
        [r,A1,A2,tau,gamma], ...
        [r,c,A,tau,gamma], ...
        [r,c,a,tau,gamma], ...
        [r,c,A,a,tau,gamma], ...
        [r,c,A1,A2,tau,gamma]};
    GE = r.*x;
    GL = x.*(r-c.*x);
    expected = { ...
        GE, ...
        GL, ...
        GE.*(x-A), ...
        GE.*x./(x+a), ...
        GE.*(x-A)./(x+a), ...
        GE.*(A1.*x-1).*(A2.*x-1), ...
        GL.*(x-A), ...
        GL.*x./(x+a), ...
        GL.*(x-A)./(x+a), ...
        GL.*(A1.*x-1).*(A2.*x-1)};
    for j = 1:10
        id = sprintf('M%02d',j);
        assert(relClose(alleeDrift(x,theta{j},id),expected{j},1e-13,1e-13), ...
            '%s does not match its independently written closed form.',id);
    end
end

function testGammaBoundaryBehavior()
    m1 = getModelRegistry('layer1'); m1 = m1(1);
    m2 = getModelRegistry('layer2'); m2 = m2(1);
    m3 = getModelRegistry('layer3'); m3 = m3(1);
    assert(m1.diffusion_derivative_handle(0,m1.default_initial_guess) == ...
        m1.default_initial_guess(end));
    assert(isinf(m2.diffusion_derivative_handle(0,m2.default_initial_guess)));
    assert(isinf(m3.diffusion_derivative_handle(0,m3.default_initial_guess)));
    assert(~ismember('gamma',m1.parameter_names) && ...
        ~ismember('gamma',m2.parameter_names) && ismember('gamma',m3.parameter_names));
end

function testDirectKEquivalence(x)
    cRegistry = getModelRegistry('layer3','c');
    KRegistry = getModelRegistry('layer3','K');
    logistic = [2,7,8,9,10];
    for j = logistic
        tc = cRegistry(j).default_initial_guess;
        tK = KRegistry(j).default_initial_guess;
        K = 1000;
        tc(1) = tK(1);
        tc(2) = tc(1)/K;
        tK(2) = K;
        if numel(tc)>2, tK(3:end) = tc(3:end); end
        assert(relClose(cRegistry(j).drift_handle(x,tc), ...
            KRegistry(j).drift_handle(x,tK),1e-13,1e-13), ...
            '%s direct-K comparison does not equal c=r/K.',cRegistry(j).model_id);
        assert(strcmp(cRegistry(j).parameter_names{2},'c'));
        assert(strcmp(KRegistry(j).parameter_names{2},'K'));
    end
end

function testNestingIdentities(x)
    r = 0.007; tau = 0.04; gamma = 0.7; A = 2; a = 5;
    assert(relClose(alleeDrift(x,[r,0,tau,gamma],'M02'), ...
        alleeDrift(x,[r,tau,gamma],'M01'),1e-13,1e-13));
    assert(relClose(alleeDrift(x,[r,0,A,tau,gamma],'M07'), ...
        alleeDrift(x,[r,A,tau,gamma],'M03'),1e-13,1e-13));
    assert(relClose(alleeDrift(x,[r,0,a,tau,gamma],'M08'), ...
        alleeDrift(x,[r,a,tau,gamma],'M04'),1e-13,1e-13));
    assert(relClose(alleeDrift(x,[r,0,A,a,tau,gamma],'M09'), ...
        alleeDrift(x,[r,A,a,tau,gamma],'M05'),1e-13,1e-13));
    assert(relClose(alleeDrift(x,[r,0.005,0.05,tau,gamma],'M06'), ...
        alleeDrift(x,[r,0,0.005,0.05,tau,gamma],'M10'),1e-13,1e-13));
    assert(relClose(alleeDrift(x,[r,0,a,tau,gamma],'M05'), ...
        alleeDrift(x,[r,a,tau,gamma],'M04'),1e-13,1e-13));
    assert(relClose(alleeDrift(x,[r,0.00001,0,a,tau,gamma],'M09'), ...
        alleeDrift(x,[r,0.00001,a,tau,gamma],'M08'),1e-13,1e-13));
end

function derivative = centralDifference(fun,x)
    h = 1e-5.*max(1,abs(x));
    derivative = (fun(x+h)-fun(x-h))./(2.*h);
end

function tf = relClose(a,b,relativeTolerance,absoluteTolerance)
    scale = max(max(abs(a),abs(b)),1);
    tf = all(abs(a-b) <= absoluteTolerance + relativeTolerance.*scale);
end
