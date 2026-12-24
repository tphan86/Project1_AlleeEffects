function tests = testLikelihoodAccuracy
%TESTLIKELIHOODACCURACY Verification of the Phase 2 likelihood hierarchy.
    tests=functiontests(localfunctions);
end

function setupOnce(testCase)
    testFile=mfilename('fullpath');
    phase2Root=fileparts(fileparts(fileparts(testFile)));
    addpath(fullfile(phase2Root,'code','models'));
    addpath(fullfile(phase2Root,'code','likelihood'));
    testCase.TestData.phase2Root=phase2Root;
end

function testEulerAndOzakiFormulaLimits(testCase)
    theta=[0.3,0.7];
    b=@(x,t) t(1)+zeros(size(x));
    sigma=@(x,t) t(2)+zeros(size(x));
    bx=@(x,t) zeros(size(x));
    trans=struct('x_from',[1;2;3],'x_to',[1.2;1.8;3.5], ...
        'dt_hours',[0.1;0.2;0.4]);
    [eulerNLL,euler]=negLogLikEuler(theta,trans,b,sigma);
    [ozakiNLL,ozaki]=negLogLikOzaki(theta,trans,b,sigma,bx);
    expectedMean=trans.x_from+theta(1).*trans.dt_hours;
    expectedVariance=theta(2)^2.*trans.dt_hours;
    expected=0.5.*sum(log(2*pi.*expectedVariance)+ ...
        (trans.x_to-expectedMean).^2./expectedVariance);
    verifyEqual(testCase,eulerNLL,expected,'RelTol',1e-13);
    verifyEqual(testCase,ozakiNLL,expected,'RelTol',1e-13);
    verifyEqual(testCase,euler.mean,expectedMean,'AbsTol',1e-14);
    verifyEqual(testCase,ozaki.variance,expectedVariance,'AbsTol',1e-14);
end

function testLampertiAndExactGBM(testCase)
    registry=getModelRegistry('layer1','c');
    model=registry(1);
    theta=[0.05,0.2];
    x=[0.5;1;3;10];
    transform=lampertiTransform(x,theta,model);
    verifyEqual(testCase,transform.y,log(x)./theta(2),'AbsTol',1e-13);
    expectedMu=theta(1)/theta(2)-theta(2)/2;
    verifyEqual(testCase,transform.mu_y, ...
        expectedMu.*ones(size(x)),'AbsTol',1e-13);
    verifyEqual(testCase,transform.inverse(transform.y),x,'RelTol',1e-13);

    dt=4; x0=10.*ones(121,1);
    logRatio=linspace(-1,1,121)';
    x1=x0.*exp(logRatio);
    trans=struct('x_from',x0,'x_to',x1,'dt_hours',dt.*ones(size(x0)));
    [~,details]=negLogLikLogDomain(theta,trans,model);
    exact=exactGBMDensity(x1,x0,dt,theta(1),theta(2));
    verifyLessThan(testCase,max(abs(details.density-exact)),1e-13);
    verifyTrue(testCase,details.exact_transition);

    layer2=getModelRegistry('layer2','c');
    half=lampertiTransform(x,[0.05,0.2],layer2(1));
    verifyEqual(testCase,half.y,2.*sqrt(x)./0.2,'RelTol',1e-13);
    verifyEqual(testCase,half.inverse(half.y),x,'RelTol',1e-13);
end

function testAitSahaliaDensityAccuracy(testCase)
    [errors,~]=densityErrors();
    verifyLessThan(testCase,errors.logdomain,1e-13);
    verifyLessThan(testCase,errors.ait_order1,1e-3);
    verifyLessThan(testCase,errors.ait_order2,5e-5);
    verifyLessThan(testCase,errors.ait_order2,errors.ait_order1);
    verifyGreaterThan(testCase,errors.euler,1e-2);
    verifyGreaterThan(testCase,errors.ozaki,1e-2);
end

function testSymbolicDerivativesAcrossRegistry(testCase)
    registry=getModelRegistry('layer1','c');
    opts=struct('max_standardized_drift',100,'max_trim_fraction',1);
    for m=1:numel(registry)
        model=registry(m);
        theta=model.default_initial_guess;
        trans=struct('x_from',[4;5],'x_to',[4.01;5.02], ...
            'dt_hours',[0.01;0.01]);
        [nll,details]=negLogLikAitSahalia(theta,trans,model,1,opts);
        verifyTrue(testCase,isfinite(nll) && nll<optsPenalty());
        verifyNotEmpty(testCase,details.derivative_source);
        verifyTrue(testCase,all(isfinite(details.mu_y_derivatives),'all'));
    end
    layer3=getModelRegistry('layer3','c');
    model=layer3(8);
    theta=model.default_initial_guess;
    trans=struct('x_from',[3;6],'x_to',[3.02;6.03], ...
        'dt_hours',[0.01;0.01]);
    [nll,details]=negLogLikAitSahalia(theta,trans,model,2,opts);
    verifyTrue(testCase,isfinite(nll) && nll<optsPenalty());
    verifyEqual(testCase,size(details.mu_y_derivatives,2),3);
end

function testParameterTransformsAndInformationCriteria(testCase)
    lb=[0,0,0]; ub=[10,10,10];
    transformOpts=struct('ordered_pairs',[2,3],'ordering_gap',1e-6);
    theta=[2,3,7];
    z=transformParameters(theta,lb,ub,'to_unbounded',transformOpts);
    recovered=transformParameters(z,lb,ub,'to_bounded',transformOpts);
    verifyEqual(testCase,recovered,theta,'AbsTol',1e-10);
    for k=1:20
        decoded=transformParameters(randn(1,3),lb,ub, ...
            'to_bounded',transformOpts);
        verifyGreaterThan(testCase,decoded(3)-decoded(2),0);
    end
    ic=computeInformationCriteria(-100,2,100);
    verifyEqual(testCase,ic.AIC,204,'AbsTol',1e-14);
    verifyEqual(testCase,ic.BIC,200+2*log(100),'AbsTol',1e-14);
    verifyEqual(testCase,ic.AICc,204+12/97,'AbsTol',1e-14);
end

function testFitAllModelsInterface(testCase)
    registry=getModelRegistry('layer1','c');
    rng(77,'twister');
    N=800; dt=0.25; r=0.05; tau=0.2;
    x0=10.*ones(N,1);
    x1=x0.*exp((r-0.5*tau^2).*dt+tau.*sqrt(dt).*randn(N,1));
    trans=struct('x_from',x0,'x_to',x1,'dt_hours',dt.*ones(N,1));
    options=struct('likelihood','euler','n_starts',1,'seed',4, ...
        'max_iterations',250,'max_function_evaluations',2000);
    [fits,summary]=fitAllModels(registry(1:2),trans,options);
    verifyEqual(testCase,numel(fits),2);
    verifyEqual(testCase,height(summary),2);
    verifyTrue(testCase,all(summary.n_transitions==N));
    verifyTrue(testCase,all(isfinite(summary.AIC)));
end

function testOptimizerFallbackAndHyperOrdering(testCase)
    registry=getModelRegistry('layer1','c');
    rng(91,'twister');
    N=500; dt=0.2; r=0.05; tau=0.2;
    x0=8.*ones(N,1);
    x1=x0.*exp((r-0.5*tau^2).*dt+tau.*sqrt(dt).*randn(N,1));
    trans=struct('x_from',x0,'x_to',x1,'dt_hours',dt.*ones(N,1));
    fallbackOptions=struct('likelihood','logdomain','use_fmincon',false, ...
        'start_points',[0.04,0.18;0.06,0.22], ...
        'max_iterations',500,'max_function_evaluations',4000);
    fit=fitOneModel(registry(1),trans,fallbackOptions);
    verifyTrue(testCase,startsWith(fit.optimizer,'fminsearch'));
    verifyTrue(testCase,fit.converged);
    verifyGreaterThan(testCase,fit.parameters(1),fit.lower_bounds(1));
    verifyLessThan(testCase,fit.parameters(2),fit.upper_bounds(2));

    hyper=registry(6);
    x0=10.*ones(250,1);
    thetaTrue=[1e-5,0.01,0.06,0.05];
    drift=hyper.drift_handle(x0,thetaTrue);
    sigma=hyper.diffusion_handle(x0,thetaTrue);
    x1=x0+drift.*dt+sigma.*sqrt(dt).*randn(size(x0));
    hyperTrans=struct('x_from',x0,'x_to',x1,'dt_hours',dt.*ones(size(x0)));
    hyperOptions=struct('likelihood','euler','use_fmincon',true, ...
        'start_points',[1e-5,0.08,0.02,0.05], ...
        'max_iterations',100,'max_function_evaluations',1200);
    hyperFit=fitOneModel(hyper,hyperTrans,hyperOptions);
    i=find(strcmp(hyperFit.parameter_names,'A1'));
    j=find(strcmp(hyperFit.parameter_names,'A2'));
    verifyLessThan(testCase,hyperFit.parameters(i),hyperFit.parameters(j));
end

function testGBMParameterBiasAtFourHours(testCase)
    trueR=0.05; trueTau=0.20; dt=4; N=30000;
    rng(20260724,'twister');
    x0=10.*ones(N,1);
    x1=x0.*exp((trueR-0.5*trueTau^2).*dt+ ...
        trueTau.*sqrt(dt).*randn(N,1));
    trans=struct('x_from',x0,'x_to',x1,'dt_hours',dt.*ones(N,1));
    registry=getModelRegistry('layer1','c');
    model=registry(1);
    methods={'euler','ozaki','logdomain','aitsahalia'};
    estimates=zeros(4,2);
    fits=cell(4,1);
    for m=1:4
        options=struct('likelihood',methods{m},'ait_order',2, ...
            'start_points',[0.04,0.18;0.06,0.22], ...
            'max_iterations',500,'max_function_evaluations',5000, ...
            'display','off');
        fits{m}=fitOneModel(model,trans,options);
        estimates(m,:)=fits{m}.parameters;
        verifyTrue(testCase,fits{m}.converged);
    end
    rBias=100.*(estimates(:,1)-trueR)./trueR;
    tauBias=100.*(estimates(:,2)-trueTau)./trueTau;
    [errors,errorVector]=densityErrors();
    report=table(string(methods(:)),estimates(:,1),estimates(:,2), ...
        rBias,tauBias,errorVector, ...
        'VariableNames',{'method','r_hat','tau_hat','r_bias_percent', ...
        'tau_bias_percent','max_abs_density_error'});
    fprintf('\n=== Exact GBM accuracy at dt=4 h (N=%d) ===\n',N);
    disp(report);

    theoreticalEulerR=(exp(trueR*dt)-1)/dt;
    theoreticalEulerTau=sqrt(exp(2*trueR*dt)* ...
        (exp(trueTau^2*dt)-1)/dt);
    verifyEqual(testCase,estimates(1,1),theoreticalEulerR,'RelTol',0.03);
    verifyEqual(testCase,estimates(1,2),theoreticalEulerTau,'RelTol',0.03);
    verifyGreaterThan(testCase,tauBias(1),20);
    verifyLessThan(testCase,tauBias(1),35);
    verifyLessThan(testCase,abs(tauBias(3)),3);
    verifyLessThan(testCase,abs(tauBias(4)),3);
    verifyLessThan(testCase,abs(rBias(3)),5);
    verifyLessThan(testCase,abs(rBias(4)),5);
    verifyLessThan(testCase,errors.ait_order2,errors.euler/100);
end

function [errors,vector]=densityErrors()
    registry=getModelRegistry('layer1','c');
    model=registry(1);
    theta=[0.05,0.2]; dt=4; x0Value=10;
    logMean=(theta(1)-0.5*theta(2)^2)*dt;
    logSD=theta(2)*sqrt(dt);
    logRatio=linspace(logMean-3*logSD,logMean+3*logSD,601)';
    x0=x0Value.*ones(size(logRatio));
    x1=x0.*exp(logRatio);
    trans=struct('x_from',x0,'x_to',x1,'dt_hours',dt.*ones(size(x0)));
    exact=exactGBMDensity(x1,x0,dt,theta(1),theta(2));
    [~,euler]=negLogLikEuler(theta,trans, ...
        model.drift_handle,model.diffusion_handle);
    [~,ozaki]=negLogLikOzaki(theta,trans, ...
        model.drift_handle,model.diffusion_handle, ...
        model.drift_derivative_handle);
    [~,logdomain]=negLogLikLogDomain(theta,trans,model);
    [~,ait1]=negLogLikAitSahalia(theta,trans,model,1);
    [~,ait2]=negLogLikAitSahalia(theta,trans,model,2);
    vector=[max(abs(euler.density-exact)); ...
        max(abs(ozaki.density-exact)); ...
        max(abs(logdomain.density-exact)); ...
        max(abs(ait2.density-exact))];
    errors=struct('euler',vector(1),'ozaki',vector(2), ...
        'logdomain',vector(3), ...
        'ait_order1',max(abs(ait1.density-exact)), ...
        'ait_order2',vector(4));
end

function density=exactGBMDensity(x1,x0,dt,r,tau)
    logIncrement=log(x1./x0);
    meanLog=(r-0.5*tau^2).*dt;
    varianceLog=tau^2.*dt;
    density=exp(-0.5.*(logIncrement-meanLog).^2./varianceLog)./ ...
        (x1.*sqrt(2*pi.*varianceLog));
end

function value=optsPenalty()
    value=1e100;
end
