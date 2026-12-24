%% run_math_analysis.m
% Phase 2, Prompt 4: reproducible checks supporting the mathematical analysis.
%
% This driver intentionally uses a small self-contained Euler stress check.
% It is not the production simulator requested in Prompt 5 and is not used for
% inference. Numerical experiments can falsify algebra or illustrate theory;
% they do not replace the scale/speed proofs in docs/mathematical_analysis.md.

clear; clc; close all;

%% Explicit Phase 2 paths
thisDir = fileparts(mfilename('fullpath'));
phase2Root = fullfile(thisDir,'..','..');
modelsDir = fullfile(phase2Root,'code','models');
analysisDir = fullfile(phase2Root,'code','analysis');
addpath(modelsDir);
addpath(analysisDir);

gammaGrid = [0.5,0.75,1];
registry = getModelRegistry('layer3','c');

%% 1. Structural existence and non-explosion audit
existenceResults = checkExistenceUniqueness(gammaGrid);
assert(height(existenceResults)==30);
assert(all(existenceResults.pathwise_unique_until_exit));
assert(all(existenceResults.global_nonexplosion_primary( ...
    ~ismember(existenceResults.model_id,["M03","M06"]))));

%% 2. Scale/speed boundary classification for every model and gamma
nRows = 30;
model_id = strings(nRows,1);
gamma = zeros(nRows,1);
near_zero_mu = zeros(nRows,1);
local_log_growth_gamma1 = zeros(nRows,1);
attainable_in_finite_time = false(nRows,1);
boundary_type = strings(nRows,1);
boundaryDetails = cell(nRows,1);
row = 0;
for g = gammaGrid
    for j = 1:10
        row = row+1;
        details = boundaryClassification(registry(j).model_id, ...
            registry(j).default_initial_guess,g);
        boundaryDetails{row} = details;
        model_id(row) = details.model_id;
        gamma(row) = g;
        near_zero_mu(row) = details.near_zero_linear_coefficient;
        local_log_growth_gamma1(row) = details.local_log_growth_at_gamma_1;
        attainable_in_finite_time(row) = details.attainable_in_finite_time;
        boundary_type(row) = details.boundary_type;
    end
end
boundaryResults = table(model_id,gamma,near_zero_mu, ...
    local_log_growth_gamma1,attainable_in_finite_time,boundary_type);
assert(all(boundaryResults.attainable_in_finite_time(boundaryResults.gamma<1)));
assert(~any(boundaryResults.attainable_in_finite_time(boundaryResults.gamma==1)));

%% 3. Moment equations for every model and gamma
momentDetails = cell(nRows,1);
moment_model_id = strings(nRows,1);
moment_gamma = zeros(nRows,1);
closure = strings(nRows,1);
row = 0;
for g = gammaGrid
    for j = 1:10
        row = row+1;
        details = momentODEs(registry(j).model_id, ...
            registry(j).default_initial_guess,g);
        momentDetails{row} = details;
        moment_model_id(row) = details.model_id;
        moment_gamma(row) = g;
        closure(row) = details.closure;

        xCheck = [0.5,2,10];
        bCheck = registry(j).drift_handle(xCheck,registry(j).default_initial_guess);
        tauIndex = strcmp(registry(j).parameter_names,'tau');
        tauCheck = registry(j).default_initial_guess(tauIndex);
        expectedL2 = 2.*xCheck.*bCheck + tauCheck^2.*xCheck.^(2*g);
        assert(relativeClose(details.second_moment_generator_handle(xCheck), ...
            expectedL2,1e-12));
    end
end
momentSummary = table(moment_model_id,moment_gamma,closure);

%% 4. Verify all valid nesting relations and reject the false a->0 claim
nestingChecks = verifyNestingRelations();
assert(nestingChecks.logistic_to_exponential_max_error < 1e-12);
assert(nestingChecks.A_zero_strongweak_to_weak_max_error < 1e-12);
assert(nestingChecks.weak_a_to_zero_max_relative_error < 1e-6);
assert(nestingChecks.joint_scaled_strong_limit_max_relative_error < 1e-4);
assert(nestingChecks.false_a_to_zero_strong_relative_gap > 0.1);

%% 5. Exact GBM density and moment verification by exact Monte Carlo
gbmCheck = verifyGBM();
assert(gbmCheck.density_integral_error < 2e-5);
assert(gbmCheck.mean_relative_error < 0.01);
assert(gbmCheck.variance_relative_error < 0.03);

%% 6. Boundary accessibility check on the local CEV normal form
boundaryMonteCarlo = verifyBoundaryAccessibility();
assert(boundaryMonteCarlo.hit_fraction(boundaryMonteCarlo.gamma==0.5)>0.05);
assert(boundaryMonteCarlo.hit_fraction(boundaryMonteCarlo.gamma==0.75)>0.01);
assert(boundaryMonteCarlo.hit_fraction(boundaryMonteCarlo.gamma==1)==0);

%% 7. Stress comparison: positive-superlinear vs logistic confinement
stressCheck = verifyExplosionAndConfinement();
assert(stressCheck.cap_fraction(stressCheck.model_id=="M03")>0.5);
assert(stressCheck.cap_fraction(stressCheck.model_id=="M06")>0.5);
assert(stressCheck.cap_fraction(stressCheck.model_id=="M07")==0);
assert(stressCheck.cap_fraction(stressCheck.model_id=="M10")==0);

%% Printed reproducibility record
fprintf('\n=== EXISTENCE / NON-EXPLOSION (unique model rows) ===\n');
disp(existenceResults(existenceResults.gamma==0.75, ...
    {'model_id','absolute_linear_growth','large_state_degree', ...
    'large_state_leading_sign','global_nonexplosion_primary'}));
fprintf('\n=== ZERO BOUNDARY CLASSIFICATION ===\n');
disp(groupsummary(boundaryResults,'gamma',{'sum'},'attainable_in_finite_time'));
fprintf('\n=== NESTING CHECKS ===\n');
disp(struct2table(nestingChecks));
fprintf('\n=== EXACT GBM CHECK ===\n');
disp(struct2table(gbmCheck));
fprintf('\n=== LOCAL CEV BOUNDARY MONTE CARLO ===\n');
disp(boundaryMonteCarlo);
fprintf('\n=== EXPLOSION / CONFINEMENT STRESS CHECK ===\n');
disp(stressCheck);
fprintf(['\nAll Prompt 4 numerical checks passed. These checks are qualitative ', ...
    'verification at declared test parameters, not fitted biological results.\n']);

%% =====================================================================
function out = verifyNestingRelations()
    x = [0.7,1,3,7,20,80];
    r = 0.008; c = 2e-5; A = 2; a = 5; tau = 0.05; g = 0.7;
    A1 = 0.005; A2 = 0.05;

    exactErrors = [ ...
        max(abs(alleeDrift(x,[r,0,tau,g],'M02')- ...
            alleeDrift(x,[r,tau,g],'M01'))), ...
        max(abs(alleeDrift(x,[r,0,A,tau,g],'M07')- ...
            alleeDrift(x,[r,A,tau,g],'M03'))), ...
        max(abs(alleeDrift(x,[r,0,a,tau,g],'M08')- ...
            alleeDrift(x,[r,a,tau,g],'M04'))), ...
        max(abs(alleeDrift(x,[r,0,A,a,tau,g],'M09')- ...
            alleeDrift(x,[r,A,a,tau,g],'M05'))), ...
        max(abs(alleeDrift(x,[r,0,A1,A2,tau,g],'M10')- ...
            alleeDrift(x,[r,A1,A2,tau,g],'M06')))];

    AZeroErrors = [ ...
        max(abs(alleeDrift(x,[r,0,a,tau,g],'M05')- ...
            alleeDrift(x,[r,a,tau,g],'M04'))), ...
        max(abs(alleeDrift(x,[r,c,0,a,tau,g],'M09')- ...
            alleeDrift(x,[r,c,a,tau,g],'M08')))];

    tinyA = 1e-9;
    weakError1 = relativeError(alleeDrift(x,[r,tinyA,tau,g],'M04'), ...
        alleeDrift(x,[r,tau,g],'M01'));
    weakError2 = relativeError(alleeDrift(x,[r,c,tinyA,tau,g],'M08'), ...
        alleeDrift(x,[r,c,tau,g],'M02'));

    xStrong = [3,5,10,20];
    tinyA = 1e-9;
    falseLimit = alleeDrift(xStrong,[r,A,tinyA,tau,g],'M05');
    pureStrong = alleeDrift(xStrong,[r,A,tau,g],'M03');
    falseLimitLogistic = alleeDrift(xStrong,[r,c,A,tinyA,tau,g],'M09');
    pureStrongLogistic = alleeDrift(xStrong,[r,c,A,tau,g],'M07');
    falseGap = max(relativeError(falseLimit,pureStrong), ...
        relativeError(falseLimitLogistic,pureStrongLogistic));

    L = 1e6;
    scaledLimit = alleeDrift(xStrong,[r*L,A,L,tau,g],'M05');
    scaledLimitLogistic = alleeDrift(xStrong, ...
        [r*L,c*L,A,L,tau,g],'M09');
    jointError = max(relativeError(scaledLimit,pureStrong), ...
        relativeError(scaledLimitLogistic,pureStrongLogistic));

    out = struct();
    out.logistic_to_exponential_max_error = max(exactErrors);
    out.A_zero_strongweak_to_weak_max_error = max(AZeroErrors);
    out.weak_a_to_zero_max_relative_error = max(weakError1,weakError2);
    out.joint_scaled_strong_limit_max_relative_error = jointError;
    out.false_a_to_zero_strong_relative_gap = falseGap;
end

function out = verifyGBM()
    rng(20260721,'twister');
    x0 = 10; r = 0.01; tau = 0.2; T = 20; nPaths = 200000;
    theta = [r,tau,1];
    theory = momentODEs('M01',theta,1);
    samples = x0.*exp((r-0.5*tau^2).*T + tau.*sqrt(T).*randn(nPaths,1));
    exactMean = theory.mean_handle(x0,T);
    exactVariance = theory.variance_handle(x0,T);
    y = logspace(log10(x0)-5,log10(x0)+5,20000);
    densityMass = trapz(y,theory.transition_density_handle(y,x0,T));

    out = struct();
    out.n_paths = nPaths;
    out.exact_mean = exactMean;
    out.monte_carlo_mean = mean(samples);
    out.mean_relative_error = abs(mean(samples)-exactMean)/exactMean;
    out.exact_variance = exactVariance;
    out.monte_carlo_variance = var(samples,1);
    out.variance_relative_error = abs(var(samples,1)-exactVariance)/exactVariance;
    out.density_integral = densityMass;
    out.density_integral_error = abs(densityMass-1);
end

function results = verifyBoundaryAccessibility()
    gamma = [0.5;0.75;1];
    hit_fraction = zeros(3,1);
    rng(8128,'twister');
    for j = 1:3
        hit_fraction(j) = simulateLocalCEV(gamma(j),0.25,1,2,1e-3,12000);
    end
    results = table(gamma,hit_fraction);
end

function fraction = simulateLocalCEV(gamma,x0,tau,T,dt,nPaths)
    nSteps = round(T/dt);
    x = x0.*ones(nPaths,1);
    absorbed = false(nPaths,1);
    rootDt = sqrt(dt);
    for n = 1:nSteps
        active = ~absorbed;
        if gamma==1
            x(active) = x(active).*exp(-0.5*tau^2*dt + ...
                tau*rootDt.*randn(sum(active),1));
        else
            xa = x(active);
            proposal = xa + tau.*xa.^gamma.*rootDt.*randn(sum(active),1);
            newHits = proposal<=0;
            activeIndices = find(active);
            absorbed(activeIndices(newHits)) = true;
            proposal(newHits) = 0;
            x(activeIndices) = proposal;
        end
    end
    fraction = mean(absorbed);
end

function results = verifyExplosionAndConfinement()
    model_id = ["M03";"M07";"M06";"M10"];
    theta = { ...
        [0.01,2,0.02,1]; ...
        [0.01,0.0001,2,0.02,1]; ...
        [0.01,0.02,0.10,0.02,1]; ...
        [0.01,0.00005,0.02,0.10,0.02,1]};
    x0 = [20;20;100;100];
    cap_fraction = zeros(4,1);
    absorbed_fraction = zeros(4,1);
    rng(271828,'twister');
    for j = 1:4
        [cap_fraction(j),absorbed_fraction(j)] = ...
            simulateCappedEM(model_id(j),theta{j},x0(j),15,0.002,400,1e6);
    end
    results = table(model_id,cap_fraction,absorbed_fraction);
end

function [capFraction,absorbedFraction] = ...
        simulateCappedEM(modelId,theta,x0,T,dt,nPaths,cap)
    nSteps = round(T/dt);
    x = x0.*ones(nPaths,1);
    capped = false(nPaths,1);
    absorbed = false(nPaths,1);
    rootDt = sqrt(dt);
    for n = 1:nSteps
        active = ~(capped|absorbed);
        if ~any(active), break; end
        xa = x(active);
        b = alleeDrift(xa,theta,modelId);
        s = alleeDiffusion(xa,theta,modelId);
        proposal = xa+b.*dt+s.*rootDt.*randn(sum(active),1);
        newAbsorbed = proposal<=0;
        newCapped = proposal>=cap | ~isfinite(proposal);
        activeIndices = find(active);
        absorbed(activeIndices(newAbsorbed)) = true;
        capped(activeIndices(newCapped)) = true;
        proposal(newAbsorbed) = 0;
        proposal(newCapped) = cap;
        x(activeIndices) = proposal;
    end
    capFraction = mean(capped);
    absorbedFraction = mean(absorbed);
end

function value = relativeError(a,b)
    value = max(abs(a-b)./max(abs(b),1e-12));
end

function tf = relativeClose(a,b,tolerance)
    tf = all(abs(a-b)<=tolerance.*max(max(abs(a),abs(b)),1));
end
