function tests = testSimulationGBM
%TESTSIMULATIONGBM Verification suite for the Phase 2 scalar SDE solvers.
    tests = functiontests(localfunctions);
end

function setupOnce(testCase)
    testFile = mfilename('fullpath');
    phase2Root = fileparts(fileparts(fileparts(testFile)));
    addpath(fullfile(phase2Root,'code','simulation'));
    addpath(fullfile(phase2Root,'code','models'));
    addpath(fullfile(phase2Root,'code','analysis'));
    testCase.TestData.phase2Root = phase2Root;
end

function testGenericOutputAndReproducibility(testCase)
    b = @(x,theta) theta(1).*x;
    sigma = @(x,theta) theta(2).*x;
    bx = @(x,theta) theta(1)+zeros(size(x));
    sigmax = @(x,theta) theta(2)+zeros(size(x));
    t = (0:0.01:0.2)';
    first = simulateSDE(b,sigma,bx,sigmax,1,t,[0.2,0.3],30, ...
        'Milstein',81,'none');
    second = simulateSDE(b,sigma,bx,sigmax,1,t,[0.2,0.3],30, ...
        'Milstein',81,'none');
    verifyEqual(testCase,first.paths,second.paths);
    verifySize(testCase,first.paths,[numel(t),30]);
    verifyEqual(testCase,first.time,t);
    verifyEqual(testCase,first.method,'Milstein');
    verifyEqual(testCase,first.parameters,[0.2,0.3]);
    verifyEqual(testCase,first.boundary_treatment,'none');
end

function testBoundaryTreatments(testCase)
    proposals = [-2,-0.5,0,0.5,2];
    [x,absorbed] = applyBoundaryTreatment(proposals,[], 'none');
    verifyEqual(testCase,x,proposals);
    verifyFalse(testCase,any(absorbed));

    [x,absorbed,stats] = applyBoundaryTreatment(proposals,[], 'absorb_zero');
    verifyEqual(testCase,x,[0,0,0,0.5,2]);
    verifyEqual(testCase,absorbed,[true,true,true,false,false]);
    verifyEqual(testCase,stats.number_newly_absorbed,3);
    [x2,absorbed2] = applyBoundaryTreatment(ones(size(x)),absorbed,'absorb_zero');
    verifyEqual(testCase,x2,[0,0,0,1,1]);
    verifyEqual(testCase,absorbed2,absorbed);

    x = applyBoundaryTreatment(proposals,[], 'truncate_zero');
    verifyEqual(testCase,x,[0,0,0,0.5,2]);
    x = applyBoundaryTreatment(proposals,[], 'reflect_zero');
    verifyEqual(testCase,x,[2,0.5,0,0.5,2]);
end

function testGBMStrongConvergenceOrders(testCase)
    x0 = 1.3; r = 0.35; tau = 0.4; T = 1;
    M = 4000; nFine = 1024; levels = [16,32,64,128,256];
    rng(90210,'twister');
    dWFine = sqrt(T/nFine).*randn(nFine,M);
    terminalW = sum(dWFine,1);
    exact = x0.*exp((r-0.5*tau^2).*T + tau.*terminalW);
    b = @(x,theta) theta(1).*x;
    sigma = @(x,theta) theta(2).*x;
    bx = @(x,theta) theta(1)+zeros(size(x));
    sigmax = @(x,theta) theta(2)+zeros(size(x));
    emError = zeros(size(levels));
    milsteinError = zeros(size(levels));

    for k = 1:numel(levels)
        N = levels(k); block = nFine/N;
        dW = squeeze(sum(reshape(dWFine,block,N,M),1));
        t = linspace(0,T,N+1)';
        opts = struct('brownian_increments',dW);
        em = simulateSDE(b,sigma,bx,sigmax,x0,t,[r,tau],M, ...
            'EM',1,'none',opts);
        mi = simulateSDE(b,sigma,bx,sigmax,x0,t,[r,tau],M, ...
            'Milstein',1,'none',opts);
        emError(k) = mean(abs(em.paths(end,:)-exact));
        milsteinError(k) = mean(abs(mi.paths(end,:)-exact));
    end
    emFit = polyfit(log(T./levels),log(emError),1);
    milsteinFit = polyfit(log(T./levels),log(milsteinError),1);
    verifyGreaterThan(testCase,emFit(1),0.42);
    verifyLessThan(testCase,emFit(1),0.65);
    verifyGreaterThan(testCase,milsteinFit(1),0.88);
    verifyLessThan(testCase,milsteinFit(1),1.12);
    verifyLessThan(testCase,milsteinError(end),emError(end));
end

function testOzakiExactForAffineAdditiveSDE(testCase)
    kappa = 1.7; mu = 2.5; sigma0 = 0.8; x0 = 0.4; dt = 0.6; M = 40000;
    b = @(x,theta) theta(1).*(theta(2)-x);
    sigma = @(x,theta) theta(3)+zeros(size(x));
    bx = @(x,theta) -theta(1)+zeros(size(x));
    unused = @(x,theta) zeros(size(x));
    out = simulateSDE(b,sigma,bx,unused,x0,[0;dt], ...
        [kappa,mu,sigma0],M,'Ozaki',17,'none');
    exactMean = mu+(x0-mu)*exp(-kappa*dt);
    exactVariance = sigma0^2*(1-exp(-2*kappa*dt))/(2*kappa);
    sampleMean = mean(out.paths(end,:));
    sampleVariance = var(out.paths(end,:),1);
    meanSE = sqrt(exactVariance/M);
    varianceSE = exactVariance*sqrt(2/(M-1));
    verifyLessThan(testCase,abs(sampleMean-exactMean),5*meanSE);
    verifyLessThan(testCase,abs(sampleVariance-exactVariance),5*varianceSE);

    explosiveB = @(x,theta) theta(1).*x;
    explosiveBx = @(x,theta) theta(1)+zeros(size(x));
    verifyError(testCase,@() simulateSDE(explosiveB,sigma,explosiveBx,unused, ...
        1,[0;1],[400,1,1],1,'Ozaki',1,'none'), ...
        'ozaki1D:unstableLinearization');
end

function testStochasticLogisticAndStrongAlleeModels(testCase)
    layer1 = getModelRegistry('layer1','c');
    logistic = layer1(2);
    thetaLogistic = [0.4,0.004,0.12]; % K=r/c=100
    tLogistic = (0:0.01:12)';
    methods = {'EM','Milstein','Ozaki'};
    for k = 1:numel(methods)
        out = simulateSDE(logistic.drift_handle,logistic.diffusion_handle, ...
            logistic.drift_derivative_handle,logistic.diffusion_derivative_handle, ...
            20,tLogistic,thetaLogistic,600,methods{k},120+k,'truncate_zero');
        verifyTrue(testCase,all(isfinite(out.paths),'all'));
        verifyGreaterThan(testCase,mean(out.paths(end,:)),60);
        verifyLessThan(testCase,mean(out.paths(end,:)),115);
    end

    strong = layer1(7);
    thetaStrong = [0.05,0.0005,20,0.02]; % K=100, A=20
    tStrong = (0:0.001:2)';
    below = simulateSDE(strong.drift_handle,strong.diffusion_handle, ...
        strong.drift_derivative_handle,strong.diffusion_derivative_handle, ...
        10,tStrong,thetaStrong,500,'Milstein',18,'absorb_zero');
    above = simulateSDE(strong.drift_handle,strong.diffusion_handle, ...
        strong.drift_derivative_handle,strong.diffusion_derivative_handle, ...
        35,tStrong,thetaStrong,500,'Milstein',19,'absorb_zero');
    verifyLessThan(testCase,mean(below.paths(end,:)),5);
    verifyGreaterThan(testCase,mean(above.paths(end,:)),80);
end

function testSquareRootNoiseAndBoundaryClassification(testCase)
    layer2 = getModelRegistry('layer2','c');
    model = layer2(1);
    theta = [0.05,1.0];
    t = (0:0.001:1.2)'; M = 2500; seed = 42;
    opts = struct('store_brownian_increments',true);
    absorbed = simulateSDE(model.drift_handle,model.diffusion_handle, ...
        model.drift_derivative_handle,model.diffusion_derivative_handle, ...
        0.2,t,theta,M,'EM',seed,'absorb_zero',opts);
    shared = struct('brownian_increments',absorbed.brownian_increments);
    truncated = simulateSDE(model.drift_handle,model.diffusion_handle, ...
        model.drift_derivative_handle,model.diffusion_derivative_handle, ...
        0.2,t,theta,M,'EM',seed,'truncate_zero',shared);
    reflected = simulateSDE(model.drift_handle,model.diffusion_handle, ...
        model.drift_derivative_handle,model.diffusion_derivative_handle, ...
        0.2,t,theta,M,'EM',seed,'reflect_zero',shared);
    milstein = simulateSDE(model.drift_handle,model.diffusion_handle, ...
        model.drift_derivative_handle,model.diffusion_derivative_handle, ...
        0.2,t,theta,M,'Milstein',seed,'absorb_zero',shared);
    ozaki = simulateSDE(model.drift_handle,model.diffusion_handle, ...
        model.drift_derivative_handle,model.diffusion_derivative_handle, ...
        0.2,t,theta,M,'Ozaki',seed,'absorb_zero',shared);

    verifyEqual(testCase,absorbed.paths,truncated.paths,'AbsTol',0);
    verifyGreaterThan(testCase,mean(absorbed.paths(end,:)==0),0.2);
    verifyEqual(testCase,nnz(reflected.paths(end,:)==0),0);
    verifyTrue(testCase,all(isfinite(milstein.paths),'all'));
    verifyTrue(testCase,all(isfinite(ozaki.paths),'all'));
    verifyGreaterThan(testCase,milstein.diagnostics.number_absorbed_at_end,0);
    verifyGreaterThan(testCase,ozaki.diagnostics.number_absorbed_at_end,0);

    half = boundaryClassification('M01',theta,0.5);
    one = boundaryClassification('M01',theta,1);
    verifyTrue(testCase,half.attainable_in_finite_time);
    verifyFalse(testCase,one.attainable_in_finite_time);
end
