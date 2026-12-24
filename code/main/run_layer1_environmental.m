function results = run_layer1_environmental(userOptions)
%RUN_LAYER1_ENVIRONMENTAL Fit the ten drifts with sigma(x)=tau*x.
%
%   RESULTS = RUN_LAYER1_ENVIRONMENTAL()
%   RESULTS = RUN_LAYER1_ENVIRONMENTAL(USEROPTIONS)
%
% Phase 2, Prompt 7. This driver answers which growth/Allee drift structures
% are supported when the diffusion is fixed to environmental scaling,
%
%       dX_t = b_m(X_t,theta_m) dt + tau X_t dW_t.
%
% The full 357-well dataset is used. Euler and Ozaki pseudo-likelihoods
% provide scans and starting values. Order-2 Ait-Sahalia fits provide the
% reported, conditional Layer 1 comparison. Model selection is organized as
% a nested scientific ladder:
%
%   1. Allee versus no-Allee drift;
%   2. comparison among Allee families;
%   3. exponential versus logistic backbone, tested through c=r/K.
%
% The driver writes only inside Phase 2:
%
%   outputs/layer1_fit_summary.mat
%   outputs/layer1_fit_summary.csv
%   figures/layer1/*.png
%   figures/layer1/*.pdf
%
% Profile-likelihood confidence intervals are computed for c in every
% logistic model. K=r/c is derived; K=Inf when c=0 or its profile-supported
% range includes c=0. The MAT file retains complete fits, scan fits, profiles,
% nested comparisons, settings, and provenance.
%
% USEROPTIONS can override these reproducible defaults:
%   seed                         20260729
%   scan_n_starts               6
%   reported_n_starts           10
%   scan_max_iterations         700
%   reported_max_iterations     1200
%   max_function_evaluations    12000
%   profile_points              21
%   profile_max_iterations      500
%   profile_max_evaluations     5000
%   profile_confidence          0.95
%   support_delta_AICc          6
%   ait_order                   2
%   zero_policy                 'exclude'
%   max_trim_fraction           0.01
%   max_standardized_drift      1
%   reuse_saved_results         false (figure-only regeneration)
%
% The Ait-Sahalia results are the requested Layer 1 reported estimates, but
% publication-level claims remain conditional on the nonlinear synthetic
% validation and goodness-of-fit stages required by later prompts.

    if nargin < 1 || isempty(userOptions), userOptions = struct(); end
    options = layerDefaults(userOptions);
    layerSpec = fixedGammaLayerSpec(options.analysis_layer);

% Resolve the Phase 2 root from this file and add only required Phase 2 code.
    thisDir = fileparts(mfilename('fullpath'));
    phase2Root = fullfile(thisDir,'..','..');
    modelsDir = fullfile(phase2Root,'code','models');
    likelihoodDir = fullfile(phase2Root,'code','likelihood');
    processedFile = fullfile(phase2Root,'data','processed','bt474_clean.mat');
    outputDir = fullfile(phase2Root,'outputs');
    figureDir = fullfile(phase2Root,'figures',layerSpec.key);
    addpath(modelsDir);
    addpath(likelihoodDir);
    if ~isfolder(outputDir), mkdir(outputDir); end
    if ~isfolder(figureDir), mkdir(figureDir); end

% Load and verify the frozen Prompt 2 transition set.
    loaded = load(processedFile,'raw','transitions','meta');
    assert(isfield(loaded,'raw') && loaded.raw.n_selected == 357, ...
        'run_layer1_environmental:wellCount', ...
        'Expected the processed full dataset to contain 357 wells.');
    assert(isequal(double(loaded.raw.N0_list(:).'),1:18), ...
        'run_layer1_environmental:N0Range', ...
        'Expected the processed dataset to span N0=1,...,18.');
    transitions = loaded.transitions;
    assert(numel(transitions.x_from) == 30447, ...
        'run_layer1_environmental:transitionCount', ...
        'Expected 30,447 within-well transitions.');
    assert(all(abs(transitions.dt_hours-4) < 1e-10), ...
        'run_layer1_environmental:timeStep', ...
        '%s expects the verified common four-hour observation interval.', ...
        layerSpec.label);

% Registry order remains M01,...,M10; gamma is fixed and is not fitted.
    models = getModelRegistry(layerSpec.key,'c');
    assert(numel(models)==10 && ...
        all(abs([models.fixed_gamma]-layerSpec.gamma)<eps));
    assert(all(strcmp({models.logistic_parameterization},'c')));

% Optional figure-only mode uses a previously completed default run. It is
% intentionally opt-in and never changes the saved scientific results.
    if options.reuse_saved_results
        saved=load(fullfile(outputDir,[layerSpec.key '_fit_summary.mat']));
        figureFiles=makeLayer1Figures(saved.reportedSummary, ...
            saved.nestedTests,saved.cProfiles,figureDir,layerSpec);
        results=struct('models',saved.models, ...
            'reported_fits',saved.reportedFits, ...
            'reported_summary',saved.reportedSummary, ...
            'scans',saved.scans,'nested_tests',saved.nestedTests, ...
            'c_profiles',saved.cProfiles, ...
            'best_structures',saved.bestStructures, ...
            'options',saved.options,'provenance',saved.provenance, ...
            'layer_spec',layerSpec, ...
            'files',struct('mat',fullfile(outputDir, ...
            [layerSpec.key '_fit_summary.mat']), ...
            'csv',fullfile(outputDir,[layerSpec.key '_fit_summary.csv']), ...
            'figures',{figureFiles}));
        fprintf('Regenerated %d %s figure files from saved results.\n', ...
            numel(figureFiles),layerSpec.label);
        return
    end

    fprintf('\n============================================================\n');
    fprintf('%s: %s\n',upper(layerSpec.label),layerSpec.diffusion);
    fprintf('357 wells, N0=1,...,18, %d transitions (%d positive pairs)\n', ...
        numel(transitions.x_from), ...
        nnz(transitions.x_from>0 & transitions.x_to>0));
    fprintf('============================================================\n');

% Euler and Ozaki are separate pseudo-likelihood scans, never pooled for IC.
    scanOptions = commonFitOptions(options);
    scanOptions.n_starts = options.scan_n_starts;
    scanOptions.max_iterations = options.scan_max_iterations;
    scanOptions.max_function_evaluations = options.max_function_evaluations;

    fprintf('\n--- Euler pseudo-likelihood scan ---\n');
    scanOptions.likelihood = 'euler';
    scanOptions.seed = options.seed;
    [eulerFits,eulerSummary] = fitLayerMethod( ...
        models,transitions,scanOptions,[]);
    displayCompact(eulerSummary);

    fprintf('\n--- Ozaki pseudo-likelihood scan ---\n');
    scanOptions.likelihood = 'ozaki';
    scanOptions.seed = options.seed+1000;
    [ozakiFits,ozakiSummary] = fitLayerMethod( ...
        models,transitions,scanOptions,[]);
    displayCompact(ozakiSummary);

% Reported fits use scan estimates plus exact nesting-limit starts.
    reportedOptions = commonFitOptions(options);
    reportedOptions.likelihood = 'aitsahalia';
    reportedOptions.ait_order = options.ait_order;
    reportedOptions.n_starts = options.reported_n_starts;
    reportedOptions.max_iterations = options.reported_max_iterations;
    reportedOptions.max_function_evaluations = ...
        options.max_function_evaluations;
    reportedOptions.seed = options.seed+2000;

    fprintf('\n--- Reported order-%d Ait-Sahalia fits ---\n', ...
        options.ait_order);
    [reportedFits,~] = fitLayerMethod( ...
        models,transitions,reportedOptions, ...
        struct('euler',{eulerFits},'ozaki',{ozakiFits}));

% Profile c for every logistic model, polishing a fit if a fixed-c run finds
% a lower objective than the nominal unrestricted optimization.
    logisticIndex = find(strcmp({models.growth_type},'logistic'));
    cProfiles = repmat(emptyProfile(),1,numel(logisticIndex));
    for q = 1:numel(logisticIndex)
        m = logisticIndex(q);
        fprintf('\nProfiling c for %s (%d of %d) ...\n', ...
            models(m).model_id,q,numel(logisticIndex));
        profileStarts = reportedFits(m).parameters;
        parents = nestedParents(models(m).model_id);
        for p = 1:numel(parents)
            parentIndex=find(strcmp({models.model_id},parents{p}),1);
            profileStarts(end+1,:)=mapNestedStart( ...
                reportedFits(parentIndex),models(m)); %#ok<AGROW>
        end
        profileStarts=uniqueStarts(profileStarts,models(m));
        profile = profileC(models(m),reportedFits(m),transitions, ...
            reportedOptions,options,profileStarts);
        if profile.best_nll < reportedFits(m).nll-1e-4
            fprintf(['  Fixed-c profiling improved the objective by %.6g; ', ...
                'polishing the unrestricted fit.\n'], ...
                reportedFits(m).nll-profile.best_nll);
            polishOptions = reportedOptions;
            polishOptions.start_points = uniqueStarts( ...
                [reportedFits(m).parameters;profile.best_parameters],models(m));
            candidate = fitOneModel(models(m),transitions,polishOptions);
            if candidate.nll < reportedFits(m).nll
                reportedFits(m) = candidate;
            end
            profile = profileC(models(m),reportedFits(m),transitions, ...
                reportedOptions,options,profileStarts);
        end
        cProfiles(q) = profile;
        fprintf('  c=%.6g, formal profile 95%% CI [%s, %s], K=%s; %s\n', ...
            profile.c_hat,formatNumber(profile.c_ci_low), ...
            formatNumber(profile.c_ci_high),formatNumber(profile.K_hat), ...
            profile.status);
    end

% Rebuild selection results after any profile-driven polishing.
    reportedSummary = summarizeFits(models,reportedFits);
    reportedSummary = appendScientificColumns( ...
        reportedSummary,models,reportedFits,cProfiles,options);
    nestedTests = nestedLadderTests(reportedFits);
    bestStructures = selectLayer3Inputs( ...
        reportedSummary,options.support_delta_AICc);
    displayCompact(reportedSummary);
    fprintf('\n--- Nested ladder tests ---\n');
    disp(nestedTests(:,{'comparison','null_id','alternative_id', ...
        'LR_statistic','p_value','reference'}));
    fprintf('%s validity-qualified support set: %s\n',layerSpec.label, ...
        strjoin(cellstr(bestStructures.best_supported),', '));
    fprintf('Formal numerical delta-AICc set: %s\n', ...
        strjoin(cellstr(bestStructures.numerical_support),', '));
    fprintf('Layer 3 input from %s (including no-Allee comparator): %s\n', ...
        layerSpec.label, ...
        strjoin(cellstr(bestStructures.layer3_input),', '));

% Provenance and complete machine-readable outputs.
    provenance = struct();
    provenance.created = datetime('now','TimeZone','local');
    provenance.driver = layerSpec.driver;
    provenance.processed_file = processedFile;
    provenance.processed_source = loaded.meta.source_file;
    provenance.n_wells = loaded.raw.n_selected;
    provenance.N0 = loaded.raw.N0_list;
    provenance.n_transitions_total = numel(transitions.x_from);
    provenance.n_transitions_positive_endpoints = ...
        nnz(transitions.x_from>0 & transitions.x_to>0);
    provenance.n_excluded_nonpositive = ...
        provenance.n_transitions_total- ...
        provenance.n_transitions_positive_endpoints;
    provenance.matlab_version = version;
    provenance.matlab_release = version('-release');
    provenance.optimization_toolbox = ~isempty(which('fmincon'));
    provenance.symbolic_toolbox = ~isempty(which('sym'));
    provenance.gamma = layerSpec.gamma;
    provenance.diffusion = layerSpec.diffusion;
    provenance.reported_likelihood = sprintf( ...
        'Ait-Sahalia order %d',options.ait_order);
    provenance.zero_policy = options.zero_policy;

    scans = struct();
    scans.euler.fits = eulerFits;
    scans.euler.summary = eulerSummary;
    scans.ozaki.fits = ozakiFits;
    scans.ozaki.summary = ozakiSummary;

    matFile = fullfile(outputDir,[layerSpec.key '_fit_summary.mat']);
    csvFile = fullfile(outputDir,[layerSpec.key '_fit_summary.csv']);
    save(matFile,'models','reportedFits','reportedSummary','scans', ...
        'nestedTests','cProfiles','bestStructures','options','provenance', ...
        'layerSpec', ...
        '-v7.3');
    writetable(reportedSummary,csvFile);

% Figures are generated from the same in-memory records saved above.
    figureFiles = makeLayer1Figures( ...
        reportedSummary,nestedTests,cProfiles,figureDir,layerSpec);

    results = struct();
    results.models = models;
    results.reported_fits = reportedFits;
    results.reported_summary = reportedSummary;
    results.scans = scans;
    results.nested_tests = nestedTests;
    results.c_profiles = cProfiles;
    results.best_structures = bestStructures;
    results.options = options;
    results.provenance = provenance;
    results.layer_spec = layerSpec;
    results.files = struct('mat',matFile,'csv',csvFile, ...
        'figures',{figureFiles});

    fprintf('\nSaved %s\nSaved %s\n',matFile,csvFile);
    fprintf('Saved %d %s figures in %s\n', ...
        numel(figureFiles),layerSpec.label,figureDir);
end

% =========================================================================
% Fitting and nested-start construction
% =========================================================================

function [fits,summary] = fitLayerMethod(models,transitions,options,scanFits)
    fitOrder = [1,3,4,5,6,2,7,8,9,10];
    fits = repmat(emptyFit(),1,numel(models));
    completed = false(1,numel(models));
    for position = 1:numel(fitOrder)
        m = fitOrder(position);
        model = models(m);
        localOptions = options;
        localOptions.seed = options.seed+m-1;

        if isempty(scanFits)
            candidate = fitOneModel(model,transitions,localOptions);
            starts = candidate.parameters;
        else
            starts = [model.default_initial_guess; ...
                scanFits.euler(m).parameters; ...
                scanFits.ozaki(m).parameters];
        end

        parents = nestedParents(model.model_id);
        for p = 1:numel(parents)
            parentIndex = find(strcmp({models.model_id},parents{p}),1);
            if completed(parentIndex)
                starts(end+1,:) = mapNestedStart( ...
                    fits(parentIndex),model); %#ok<AGROW>
            end
        end

        if isempty(scanFits)
            if size(starts,1)>1
                nestedOptions = localOptions;
                nestedOptions.start_points = uniqueStarts(starts,model);
                nestedCandidate = fitOneModel( ...
                    model,transitions,nestedOptions);
                candidate = chooseBetterFit(candidate,nestedCandidate);
            end
        else
            starts = expandStarts(starts,model, ...
                localOptions.n_starts,localOptions.seed);
            localOptions.start_points = starts;
            candidate = fitOneModel(model,transitions,localOptions);
        end

        fits(m) = candidate;
        completed(m) = true;
        fprintf('%s %-12s NLL=%12.4f parameters: %s\n', ...
            upper(options.likelihood),model.model_id,candidate.nll, ...
            parameterString(candidate.parameter_names,candidate.parameters));
    end
    summary = summarizeFits(models,fits);
end

function parents = nestedParents(modelID)
    switch modelID
        case 'M02', parents = {'M01'};
        case 'M04', parents = {'M01'};
        case 'M05', parents = {'M04'};
        case 'M07', parents = {'M03'};
        case 'M08', parents = {'M02','M04'};
        case 'M09', parents = {'M05','M08'};
        case 'M10', parents = {'M06'};
        otherwise, parents = {};
    end
end

function theta = mapNestedStart(parentFit,alternativeModel)
    theta = double(alternativeModel.default_initial_guess(:).');
    names = alternativeModel.parameter_names;
    for j = 1:numel(names)
        match = find(strcmp(parentFit.parameter_names,names{j}),1);
        if ~isempty(match)
            theta(j) = parentFit.parameters(match);
        else
            switch names{j}
                case 'c'
                    theta(j) = alternativeModel.lower_bounds(j);
                case 'a'
                    theta(j) = alternativeModel.lower_bounds(j);
                case 'A'
                    theta(j) = 0;
            end
        end
    end
end

function starts = expandStarts(starts,model,targetCount,seed)
    starts = uniqueStarts(starts,model);
    if size(starts,1) >= targetCount
        starts = starts(1:targetCount,:);
        return
    end
    pairs = hyperPairs(model);
    transformOptions = struct('ordered_pairs',pairs,'ordering_gap',1e-8);
    rng(seed,'twister');
    source = starts;
    q = 1;
    while size(starts,1) < targetCount
        base = source(mod(q-1,size(source,1))+1,:);
        z = transformParameters(base,model.lower_bounds, ...
            model.upper_bounds,'to_unbounded',transformOptions);
        z = z+0.65.*randn(size(z));
        jittered = transformParameters(z,model.lower_bounds, ...
            model.upper_bounds,'to_bounded',transformOptions);
        starts(end+1,:) = jittered; %#ok<AGROW>
        starts = uniqueStarts(starts,model);
        q = q+1;
    end
end

function starts = uniqueStarts(starts,model)
    pairs = hyperPairs(model);
    transformOptions = struct('ordered_pairs',pairs,'ordering_gap',1e-8);
    cleaned = zeros(size(starts));
    for row = 1:size(starts,1)
        z = transformParameters(starts(row,:),model.lower_bounds, ...
            model.upper_bounds,'to_unbounded',transformOptions);
        cleaned(row,:) = transformParameters(z,model.lower_bounds, ...
            model.upper_bounds,'to_bounded',transformOptions);
    end
    rounded = round(cleaned,12,'significant');
    [~,keep] = unique(rounded,'rows','stable');
    starts = cleaned(sort(keep),:);
end

function fit = chooseBetterFit(first,second)
    if second.nll < first.nll
        fit = second;
    else
        fit = first;
    end
end

function pairs = hyperPairs(model)
    pairs = zeros(0,2);
    if strcmp(model.allee_type,'hyper')
        pairs = [find(strcmp(model.parameter_names,'A1'),1), ...
            find(strcmp(model.parameter_names,'A2'),1)];
    end
end

% =========================================================================
% Profile likelihood for c and derived K
% =========================================================================

function profile = profileC( ...
        model,fit,transitions,fitOptions,options,baseStarts)
    cIndex = find(strcmp(model.parameter_names,'c'),1);
    rIndex = find(strcmp(model.parameter_names,'r'),1);
    assert(~isempty(cIndex) && ~isempty(rIndex));
    cHat = fit.parameters(cIndex);
    rHat = fit.parameters(rIndex);
    maximumState = max(transitions.x_from);
    cScale = max([cHat,rHat/max(maximumState,1), ...
        model.default_initial_guess(cIndex),1e-9]);
    lowPositive = max(cScale/128,1e-12);
    highPositive = min(model.upper_bounds(cIndex),cScale*128);
    positiveGrid = logspace(log10(lowPositive),log10(highPositive), ...
        max(options.profile_points-2,5));
    cGrid = unique([0,cHat,positiveGrid]);
    cGrid = sort(cGrid(:));

    nGrid = numel(cGrid);
    nll = inf(nGrid,1);
    theta = nan(nGrid,numel(fit.parameters));
    exitflag = nan(nGrid,1);
    warm = fit.parameters;
    for j = 1:nGrid
        starts = [warm;fit.parameters;baseStarts];
        [theta(j,:),nll(j),exitflag(j)] = fitAtFixedC( ...
            model,transitions,cGrid(j),starts,fitOptions,options);
        if isfinite(nll(j)) && nll(j)<fitOptions.penalty
            warm = theta(j,:);
        end
    end

% Extend upward if the likelihood cutoff has not yet been crossed.
    critical = chiSquareOneCritical(options.profile_confidence);
    baseline = min([fit.nll; nll]);
    while 2*(nll(end)-baseline) < critical && ...
            cGrid(end) < model.upper_bounds(cIndex) && numel(cGrid)<60
        nextC = min(model.upper_bounds(cIndex),max(cGrid(end)*4,cScale*4));
        if nextC <= cGrid(end)*(1+1e-12), break; end
        [nextTheta,nextNLL,nextExit] = fitAtFixedC( ...
            model,transitions,nextC,[warm;fit.parameters;baseStarts], ...
            fitOptions,options);
        cGrid(end+1,1) = nextC; %#ok<AGROW>
        theta(end+1,:) = nextTheta; %#ok<AGROW>
        nll(end+1,1) = nextNLL; %#ok<AGROW>
        exitflag(end+1,1) = nextExit; %#ok<AGROW>
        if isfinite(nextNLL) && nextNLL<fitOptions.penalty, warm=nextTheta; end
    end

    [bestNLL,bestIndex] = min(nll);
    baseline = min(fit.nll,bestNLL);
    likelihoodRatio = 2.*max(0,nll-baseline);
    [ciLow,ciHigh,upperBounded] = connectedProfileInterval( ...
        cGrid,likelihoodRatio,cHat,critical);
    finiteProfile=isfinite(nll) & nll<fitOptions.penalty/10;
    [~,profileCenter]=min(likelihoodRatio);
    if cGrid(1)==0 && finiteProfile(1) && likelihoodRatio(1)<=critical
        leftResolved=true;
    else
        leftResolved=any(finiteProfile(1:profileCenter) & ...
            likelihoodRatio(1:profileCenter)>critical);
    end
    rightResolved=any(finiteProfile(profileCenter:end) & ...
        likelihoodRatio(profileCenter:end)>critical);
    guardActive=fit.likelihood_details.max_standardized_drift >= ...
        0.98*fitOptions.max_standardized_drift;
    profileReliable=leftResolved && rightResolved && ~guardActive;
    if guardActive
        profileStatus="unreliable: reported fit lies on Ait-Sahalia validity guard";
    elseif ~leftResolved || ~rightResolved
        profileStatus="unreliable: finite profile does not resolve both interval sides";
    else
        profileStatus="resolved";
    end

    KHat = Inf;
    if cHat>max(1e-12,1e-8*cScale), KHat=rHat/cHat; end
    accepted = likelihoodRatio<=critical;
    Kvalues = theta(accepted,rIndex)./cGrid(accepted);
    Kvalues(cGrid(accepted)==0) = Inf;
    finiteK = Kvalues(isfinite(Kvalues) & Kvalues>=0);
    if isempty(finiteK), KLow=NaN; else, KLow=min(finiteK); end
    if any(isinf(Kvalues)) || ~upperBounded
        KHigh=Inf;
    elseif isempty(finiteK)
        KHigh=NaN;
    else
        KHigh=max(finiteK);
    end

    profile = emptyProfile();
    profile.model_id = model.model_id;
    profile.c_hat = cHat;
    profile.c_ci_low = ciLow;
    profile.c_ci_high = ciHigh;
    profile.confidence = options.profile_confidence;
    profile.critical_LR = critical;
    profile.includes_zero = ciLow<=0;
    profile.upper_bounded = upperBounded;
    profile.crowding_detectable = ciLow>0 && profileReliable;
    profile.reliable = profileReliable;
    profile.status = profileStatus;
    profile.n_finite = nnz(finiteProfile);
    profile.K_hat = KHat;
    profile.K_supported_low = KLow;
    profile.K_supported_high = KHigh;
    profile.c_grid = cGrid;
    profile.nll = nll;
    profile.likelihood_ratio = likelihoodRatio;
    profile.parameters = theta;
    profile.exitflag = exitflag;
    profile.best_nll = bestNLL;
    profile.best_parameters = theta(bestIndex,:);
    profile.baseline_nll = baseline;
end

function [thetaBest,nllBest,exitBest] = fitAtFixedC( ...
        model,transitions,cValue,starts,fitOptions,options)
    cIndex = find(strcmp(model.parameter_names,'c'),1);
    lb = double(model.lower_bounds(:).');
    ub = double(model.upper_bounds(:).');
    objective = @(theta) safeAitObjective( ...
        theta,model,transitions,fitOptions);
    starts(:,cIndex) = cValue;
    nllBest = Inf;
    thetaBest = starts(1,:);
    exitBest = -99;
    initialNLL=inf(size(starts,1),1);
    for s=1:size(starts,1)
        starts(s,:)=min(max(starts(s,:),lb),ub);
        starts(s,cIndex)=cValue;
        initialNLL(s)=objective(starts(s,:));
        if isfinite(initialNLL(s)) && initialNLL(s)<nllBest
            thetaBest=starts(s,:); nllBest=initialNLL(s); exitBest=0;
        end
    end
    [~,runOrder]=sort(initialNLL);
    runOrder=runOrder(1:min(2,numel(runOrder)));

    if ~isempty(which('fmincon'))
        Aeq = zeros(1,numel(lb)); Aeq(cIndex)=1; beq=cValue;
        [Aineq,bineq] = hyperConstraint(model,options.ordering_gap);
        solverOptions = optimoptions('fmincon','Algorithm','sqp', ...
            'Display','off', ...
            'MaxIterations',options.profile_max_iterations, ...
            'MaxFunctionEvaluations',options.profile_max_evaluations, ...
            'OptimalityTolerance',1e-7,'StepTolerance',1e-9, ...
            'FunctionTolerance',1e-7);
        for s = runOrder(:).'
            theta0 = min(max(starts(s,:),lb),ub);
            theta0(cIndex)=cValue;
            try
                [theta,nll,exitflag] = fmincon(objective,theta0, ...
                    Aineq,bineq,Aeq,beq,lb,ub,[],solverOptions);
            catch
                theta=theta0; nll=fitOptions.penalty; exitflag=-99;
            end
            if isfinite(nll) && nll<nllBest
                thetaBest=theta(:).'; nllBest=nll; exitBest=exitflag;
            end
        end
    else
        free = setdiff(1:numel(lb),cIndex,'stable');
        freePairs = adjustedHyperPairs(model,free);
        transformOptions = struct('ordered_pairs',freePairs, ...
            'ordering_gap',options.ordering_gap);
        solverOptions = optimset('Display','off', ...
            'MaxIter',options.profile_max_iterations, ...
            'MaxFunEvals',options.profile_max_evaluations, ...
            'TolX',1e-9,'TolFun',1e-7);
        for s = runOrder(:).'
            theta0=starts(s,:);
            theta0(cIndex)=cValue;
            z0=transformParameters(theta0(free),lb(free),ub(free), ...
                'to_unbounded',transformOptions);
            objectiveZ=@(z) fixedCObjective(z,theta0,cIndex,cValue, ...
                free,lb,ub,transformOptions,objective);
            try
                [z,nll,exitflag]=fminsearch(objectiveZ,z0,solverOptions);
                theta=theta0;
                theta(free)=transformParameters(z,lb(free),ub(free), ...
                    'to_bounded',transformOptions);
                theta(cIndex)=cValue;
            catch
                theta=theta0; nll=fitOptions.penalty; exitflag=-99;
            end
            if isfinite(nll) && nll<nllBest
                thetaBest=theta; nllBest=nll; exitBest=exitflag;
            end
        end
    end
end

function value = fixedCObjective(z,theta,cIndex,cValue,free,lb,ub, ...
        transformOptions,objective)
    theta(free)=transformParameters(z,lb(free),ub(free), ...
        'to_bounded',transformOptions);
    theta(cIndex)=cValue;
    value=objective(theta);
end

function value = safeAitObjective(theta,model,transitions,fitOptions)
    try
        value=negLogLikAitSahalia(theta,transitions,model, ...
            fitOptions.ait_order,fitOptions);
        if ~isfinite(value) || ~isreal(value), value=fitOptions.penalty; end
    catch
        value=fitOptions.penalty;
    end
end

function [A,b] = hyperConstraint(model,gap)
    A=zeros(0,numel(model.parameter_names)); b=zeros(0,1);
    if strcmp(model.allee_type,'hyper')
        i=find(strcmp(model.parameter_names,'A1'),1);
        j=find(strcmp(model.parameter_names,'A2'),1);
        A=zeros(1,numel(model.parameter_names));
        A(i)=1; A(j)=-1; b=-gap;
    end
end

function pairs = adjustedHyperPairs(model,free)
    pairs=zeros(0,2);
    if strcmp(model.allee_type,'hyper')
        original=hyperPairs(model);
        i=find(free==original(1),1);
        j=find(free==original(2),1);
        if ~isempty(i) && ~isempty(j), pairs=[i,j]; end
    end
end

function [low,high,upperBounded] = connectedProfileInterval( ...
        grid,LR,cHat,critical)
    [~,center] = min(abs(grid-cHat));
    if LR(center)>critical, [~,center]=min(LR); end

    leftCross=find(LR(1:center)>critical,1,'last');
    if isempty(leftCross)
        low=grid(1);
    else
        low=interpolateCrossing(grid(leftCross:leftCross+1), ...
            LR(leftCross:leftCross+1),critical);
    end

    relative=find(LR(center+1:end)>critical,1,'first');
    if isempty(relative)
        high=Inf; upperBounded=false;
    else
        rightCross=center+relative;
        high=interpolateCrossing(grid(rightCross-1:rightCross), ...
            LR(rightCross-1:rightCross),critical);
        upperBounded=true;
    end
end

function crossing = interpolateCrossing(x,y,target)
    if x(1)>0 && x(2)>0
        lx=log(x);
        crossing=exp(lx(1)+(target-y(1))*diff(lx)/diff(y));
    else
        crossing=x(1)+(target-y(1))*diff(x)/diff(y);
    end
    crossing=max(min(crossing,max(x)),min(x));
end

function critical = chiSquareOneCritical(confidence)
% chi2inv(confidence,1) without requiring Statistics Toolbox.
    critical=2.*erfinv(confidence).^2;
end

% =========================================================================
% Summaries, tests, decisions, and figures
% =========================================================================

function summary = summarizeFits(models,fits)
    count=numel(fits);
    model_id=strings(count,1); model_name=strings(count,1);
    growth_type=strings(count,1); allee_type=strings(count,1);
    k=zeros(count,1); n_transitions=zeros(count,1); logLik=zeros(count,1);
    AIC=zeros(count,1); AICc=zeros(count,1); BIC=zeros(count,1);
    converged=false(count,1); bound_hit=false(count,1);
    optimizer=strings(count,1); parameters=strings(count,1);
    excluded_nonpositive=zeros(count,1);
    for m=1:count
        model_id(m)=fits(m).model_id;
        model_name(m)=fits(m).model_name;
        growth_type(m)=models(m).growth_type;
        allee_type(m)=models(m).allee_type;
        k(m)=fits(m).k;
        n_transitions(m)=fits(m).n_transitions;
        logLik(m)=fits(m).logLik;
        AIC(m)=fits(m).AIC;
        AICc(m)=fits(m).AICc;
        BIC(m)=fits(m).BIC;
        converged(m)=fits(m).converged;
        bound_hit(m)=fits(m).bound_hits.any;
        optimizer(m)=fits(m).optimizer;
        parameters(m)=parameterString( ...
            fits(m).parameter_names,fits(m).parameters);
        excluded_nonpositive(m)=fits(m).n_excluded_nonpositive;
    end
    delta_AIC=AIC-min(AIC);
    delta_AICc=AICc-min(AICc);
    delta_BIC=BIC-min(BIC);
    AIC_weight=informationWeights(AIC);
    AICc_weight=informationWeights(AICc);
    BIC_weight=informationWeights(BIC);
    summary=table(model_id,model_name,growth_type,allee_type,k, ...
        n_transitions,excluded_nonpositive,logLik,AIC,AICc,BIC, ...
        delta_AIC,delta_AICc,delta_BIC,AIC_weight,AICc_weight,BIC_weight, ...
        converged,bound_hit,optimizer,parameters);
    summary=sortrows(summary,'AICc');
    summary.rank_AICc=(1:height(summary)).';
    summary=movevars(summary,'rank_AICc','Before','model_id');
end

function summary = appendScientificColumns( ...
        summary,models,fits,profiles,options)
    n=height(summary);
    c=nan(n,1); c_CI_low=nan(n,1); c_CI_high=nan(n,1);
    c_CI_includes_zero=false(n,1); crowding_detectable=false(n,1);
    K=nan(n,1); K_supported_low=nan(n,1); K_supported_high=nan(n,1);
    biological_region=strings(n,1);
    validity_guard_active=false(n,1);
    reported_fit_reliable=false(n,1);
    c_profile_reliable=false(n,1);
    c_profile_status=strings(n,1);
    for row=1:n
        m=find(strcmp({models.model_id},summary.model_id(row)),1);
        biological_region(row)=biologicalRegion(models(m),fits(m));
        details=fits(m).likelihood_details;
        validity_guard_active(row)= ...
            details.max_standardized_drift >= ...
            0.98*options.max_standardized_drift;
        reported_fit_reliable(row)=fits(m).converged && ...
            fits(m).nll<options.penalty && ...
            ~validity_guard_active(row) && ...
            details.trim_fraction<=options.max_trim_fraction;
        if strcmp(models(m).growth_type,'logistic')
            p=find(strcmp({profiles.model_id},models(m).model_id),1);
            c(row)=profiles(p).c_hat;
            c_CI_low(row)=profiles(p).c_ci_low;
            c_CI_high(row)=profiles(p).c_ci_high;
            c_CI_includes_zero(row)=profiles(p).includes_zero;
            crowding_detectable(row)=profiles(p).crowding_detectable;
            K(row)=profiles(p).K_hat;
            K_supported_low(row)=profiles(p).K_supported_low;
            K_supported_high(row)=profiles(p).K_supported_high;
            c_profile_reliable(row)=profiles(p).reliable;
            c_profile_status(row)=profiles(p).status;
        else
            c_profile_status(row)="not applicable";
        end
    end
    summary.c=c;
    summary.c_CI_low=c_CI_low;
    summary.c_CI_high=c_CI_high;
    summary.c_CI_includes_zero=c_CI_includes_zero;
    summary.crowding_detectable=crowding_detectable;
    summary.K_derived=K;
    summary.K_supported_low=K_supported_low;
    summary.K_supported_high=K_supported_high;
    summary.biological_region=biological_region;
    summary.validity_guard_active=validity_guard_active;
    summary.reported_fit_reliable=reported_fit_reliable;
    summary.c_profile_reliable=c_profile_reliable;
    summary.c_profile_status=c_profile_status;
end

function region = biologicalRegion(model,fit)
    theta=fit.parameters;
    switch model.allee_type
        case 'none'
            region="no Allee factor";
        case 'weak'
            a=theta(strcmp(model.parameter_names,'a'));
            if a<=model.lower_bounds(strcmp(model.parameter_names,'a'))+1e-4
                region="weak factor collapsed to no-Allee limit";
            else
                region="weak Allee slowing";
            end
        case 'strong'
            A=theta(strcmp(model.parameter_names,'A'));
            if A<=1e-6
                region="threshold collapsed to zero";
            else
                region="positive strong threshold";
            end
        case 'strong_weak'
            A=theta(strcmp(model.parameter_names,'A'));
            if A>1e-6
                region="positive strong threshold";
            elseif A<-1e-6
                region="negative-A inverse low-density effect";
            else
                region="A=0 weak-Allee submodel";
            end
        case 'hyper'
            region="exploratory two-threshold factor";
    end
end

function tests = nestedLadderTests(fits)
    definitions = { ...
        'Crowding: none','M01','M02','c=0','boundary_mixture'; ...
        'Crowding: strong','M03','M07','c=0','boundary_mixture'; ...
        'Crowding: weak','M04','M08','c=0','boundary_mixture'; ...
        'Crowding: strong-weak','M05','M09','c=0','boundary_mixture'; ...
        'Crowding: hyper','M06','M10','c=0','boundary_mixture'; ...
        'Weak versus none, exponential','M01','M04','a=0','nonregular_boundary'; ...
        'Weak versus none, logistic','M02','M08','a=0','nonregular_boundary'; ...
        'Strong-weak versus weak, exponential','M04','M05','A=0','chi_square_1'; ...
        'Strong-weak versus weak, logistic','M08','M09','A=0','chi_square_1'};
    count=size(definitions,1);
    comparison=strings(count,1); null_id=strings(count,1);
    alternative_id=strings(count,1); nesting_parameter=strings(count,1);
    logLik_null=zeros(count,1); logLik_alternative=zeros(count,1);
    LR_statistic=zeros(count,1); p_value=zeros(count,1);
    reference=strings(count,1); caveat=strings(count,1);
    for q=1:count
        null=find(strcmp({fits.model_id},definitions{q,2}),1);
        alternative=find(strcmp({fits.model_id},definitions{q,3}),1);
        comparison(q)=definitions{q,1};
        null_id(q)=definitions{q,2};
        alternative_id(q)=definitions{q,3};
        nesting_parameter(q)=definitions{q,4};
        logLik_null(q)=fits(null).logLik;
        logLik_alternative(q)=fits(alternative).logLik;
        LR_statistic(q)=max(0,2*(logLik_alternative(q)-logLik_null(q)));
        chiSurvival=erfc(sqrt(LR_statistic(q)/2));
        switch definitions{q,5}
            case 'boundary_mixture'
                p_value(q)=min(1,0.5*chiSurvival);
                reference(q)="0.5 chi0^2 + 0.5 chi1^2";
                caveat(q)="One-sided c>=0 boundary approximation.";
            case 'nonregular_boundary'
                p_value(q)=min(1,0.5*chiSurvival);
                reference(q)="screening 0.5 chi0^2 + 0.5 chi1^2";
                caveat(q)=strcat( ...
                    "a=0 is a boundary limit; use bootstrap confirmation ", ...
                    "before publication.");
            otherwise
                p_value(q)=chiSurvival;
                reference(q)="chi1^2";
                caveat(q)="A is signed, so A=0 is interior under this registry.";
        end
    end
    tests=table(comparison,null_id,alternative_id,nesting_parameter, ...
        logLik_null,logLik_alternative,LR_statistic,p_value,reference,caveat);
end

function selection = selectLayer3Inputs(summary,deltaThreshold)
    numerical=summary.model_id(summary.delta_AICc<=deltaThreshold & ...
        summary.converged);
    reliable=summary.reported_fit_reliable;
    if any(reliable)
        reliableMinimum=min(summary.AICc(reliable));
        stable=summary.model_id(reliable & ...
            summary.AICc-reliableMinimum<=deltaThreshold);
    else
        stable=summary.model_id(1);
    end
    noAllee=summary(strcmp(summary.allee_type,'none'),:);
    noAllee=sortrows(noAllee,'AICc');
    comparator=noAllee.model_id(1);
    layer3=unique([stable;numerical;comparator],'stable');
    selection=struct();
    selection.rule=sprintf(['Validity-qualified models within %.3g AICc ', ...
        'units of the best validity-qualified fit'],deltaThreshold);
    selection.numerical_rule=sprintf( ...
        'Converged models with formal delta AICc <= %.3g',deltaThreshold);
    selection.numerical_best=summary.model_id(1);
    selection.numerical_support=numerical;
    selection.best_supported=stable;
    selection.validity_flagged=setdiff(numerical,stable,'stable');
    selection.no_allee_comparator=comparator;
    selection.layer3_input=layer3;
    selection.note=[ ...
        "A numerical winner at the Ait-Sahalia validity cutoff is retained "; ...
        "as a sensitivity candidate, not accepted as stable evidence."; ...
        "The no-Allee comparator is retained so Layer 3 can test drift/noise confounding."];
end

function files = makeLayer1Figures( ...
    summary,nestedTests,profiles,figureDir,layerSpec)
    files={};
    ids=categorical(summary.model_id,summary.model_id,'Ordinal',true);

% Figure 1: all three information criteria and normalized weights.
    f=figure('Visible','off','Color','w','Position',[60 60 1250 620]);
    tiledlayout(1,2,'TileSpacing','compact','Padding','compact');
    nexttile;
    deltaPlot=log10(1+[summary.delta_AIC,summary.delta_AICc, ...
        summary.delta_BIC]);
    bar(ids,deltaPlot, ...
        'grouped');
    yline(log10(3),':'); yline(log10(7),'--');
    ylabel('log_{10}(1 + criterion difference)');
    title(layerSpec.label+" model comparison");
    legend({'AIC','AICc','BIC'},'Location','northwest');
    grid on;
    nexttile;
    weightData=max([summary.AIC_weight,summary.AICc_weight, ...
        summary.BIC_weight],1e-300);
    bar(ids,weightData,'grouped');
    set(gca,'YScale','log');
    ylabel('Normalized model weight (log scale)');
    title('Akaike and Schwarz weights');
    legend({'AIC','AICc','BIC'},'Location','southwest');
    grid on;
    sgtitle(layerSpec.noise_title+": ten drift structures");
    files=saveFigurePair(f,figureDir, ...
        [layerSpec.key '_information_criteria'],files);

% Figure 2: nested ladder and c intervals.
    f=figure('Visible','off','Color','w','Position',[60 60 1250 760]);
    tiledlayout(2,2,'TileSpacing','compact','Padding','compact');
    nexttile;
    types=["none","strong","weak","strong_weak","hyper"];
    typeLabels=["none","strong","weak","strong-weak","hyper"];
    bestDelta=nan(size(types));
    for j=1:numel(types)
        rows=strcmp(summary.allee_type,types(j));
        bestDelta(j)=min(summary.delta_AICc(rows));
    end
    bar(categorical(typeLabels,typeLabels,'Ordinal',true), ...
        log10(1+bestDelta));
    yline(log10(3),':'); yline(log10(7),'--');
    ylabel('log_{10}(1 + best delta AICc)');
    title('(i)-(ii) No-Allee and Allee-family ladder');
    grid on;

    nexttile;
    crowdingRows=startsWith(nestedTests.comparison,"Crowding:");
    crowding=nestedTests(crowdingRows,:);
    bar(categorical(crowding.alternative_id, ...
        crowding.alternative_id,'Ordinal',true),crowding.LR_statistic);
    yline(chiSquareOneCritical(0.95),'--');
    ylabel('Likelihood-ratio statistic');
    title('(iii) Logistic versus exponential (c=0)');
    grid on;

    nexttile([1 2]);
    modelIDs=string({profiles.model_id});
    estimates=[profiles.c_hat];
    lower=[profiles.c_ci_low];
    upper=[profiles.c_ci_high];
    finiteUpper=upper;
    finiteUpper(~isfinite(finiteUpper))=max(estimates+max(estimates,1e-8));
    errorbar(1:numel(profiles),estimates,estimates-lower, ...
        finiteUpper-estimates,'o','LineWidth',1.4,'MarkerFaceColor',[0.1 0.45 0.8]);
    hold on;
    flagged=~[profiles.reliable];
    plot(find(flagged),estimates(flagged),'rx','MarkerSize',11,'LineWidth',2);
    xlim([0.5,numel(profiles)+0.5]);
    xticks(1:numel(profiles)); xticklabels(modelIDs);
    ylabel('c estimate and 95% profile interval');
    title('Density-dependence coefficient c=r/K (red x = flagged profile)');
    grid on;
    sgtitle(layerSpec.label+" nested scientific ladder");
    files=saveFigurePair(f,figureDir, ...
        [layerSpec.key '_nested_ladder'],files);

% Figure 3: one profile-likelihood curve for each logistic model.
    f=figure('Visible','off','Color','w','Position',[60 40 1100 820]);
    tiledlayout(3,2,'TileSpacing','compact','Padding','compact');
    for q=1:numel(profiles)
        nexttile;
        cValues=profiles(q).c_grid;
        positive=cValues(cValues>0);
        if isempty(positive), plot(0,profiles(q).likelihood_ratio,'o');
        else
            displayGrid=cValues;
            displayGrid(displayGrid==0)=min(positive)/3;
            semilogx(displayGrid,profiles(q).likelihood_ratio, ...
                '-o','MarkerSize',3,'LineWidth',1.1);
            xline(max(profiles(q).c_hat,min(positive)/3),':');
        end
        yline(profiles(q).critical_LR,'--');
        ylim([0,max(8,min(30,max(profiles(q).likelihood_ratio(isfinite( ...
            profiles(q).likelihood_ratio))))+1)]);
        xlabel('c (zero shown at left plotting floor)');
        ylabel('2[profile NLL - minimum]');
        if profiles(q).reliable
            title(profiles(q).model_id);
        else
            title(profiles(q).model_id+" (flagged)");
        end
        grid on;
    end
    sgtitle(layerSpec.label+" profile likelihoods for c");
    files=saveFigurePair(f,figureDir, ...
        [layerSpec.key '_c_profiles'],files);
end

function files = saveFigurePair(f,folder,stem,files)
    png=fullfile(folder,[stem '.png']);
    pdf=fullfile(folder,[stem '.pdf']);
    exportgraphics(f,png,'Resolution',300);
    exportgraphics(f,pdf,'ContentType','vector');
    close(f);
    files=[files,{png,pdf}];
end

function displayCompact(summary)
    available={'rank_AICc','model_id','logLik','AIC','AICc','BIC', ...
        'delta_AICc','AICc_weight','BIC_weight','converged','bound_hit', ...
        'c','c_CI_low','c_CI_high','K_derived','biological_region'};
    keep=available(ismember(available,summary.Properties.VariableNames));
    disp(summary(:,keep));
end

% =========================================================================
% Small utilities and defaults
% =========================================================================

function options = layerDefaults(user)
    options=struct();
    options.analysis_layer='layer1';
    options.seed=20260729;
    options.scan_n_starts=6;
    options.reported_n_starts=10;
    options.scan_max_iterations=700;
    options.reported_max_iterations=1200;
    options.max_function_evaluations=12000;
    options.profile_points=21;
    options.profile_max_iterations=500;
    options.profile_max_evaluations=5000;
    options.profile_confidence=0.95;
    options.support_delta_AICc=6;
    options.ait_order=2;
    options.zero_policy='exclude';
    options.state_floor=0.5;
    options.max_trim_fraction=0.01;
    options.max_standardized_drift=1;
    options.ordering_gap=1e-8;
    options.penalty=1e100;
    options.reuse_saved_results=false;
    names=fieldnames(user);
    for q=1:numel(names), options.(names{q})=user.(names{q}); end
    validateattributes(options.profile_confidence,{'numeric'}, ...
        {'scalar','>',0,'<',1});
    validateattributes(options.profile_points,{'numeric'}, ...
        {'scalar','integer','>=',9});
    assert(ismember(options.ait_order,[1,2]));
end

function spec = fixedGammaLayerSpec(layer)
    layer=lower(string(layer));
    switch layer
        case "layer1"
            spec=struct( ...
                'key','layer1', ...
                'label','Layer 1', ...
                'driver','run_layer1_environmental', ...
                'gamma',1, ...
                'diffusion','environmental noise sigma(x)=tau*x', ...
                'noise_title','Environmental-noise layer');
        case "layer2"
            spec=struct( ...
                'key','layer2', ...
                'label','Layer 2', ...
                'driver','run_layer2_demographic', ...
                'gamma',0.5, ...
                'diffusion','demographic noise sigma(x)=tau*sqrt(x)', ...
                'noise_title','Demographic-noise layer');
        otherwise
            error('run_layer1_environmental:analysisLayer', ...
                'analysis_layer must be ''layer1'' or ''layer2''.');
    end
end

function fitOptions = commonFitOptions(options)
    fitOptions=struct();
    fitOptions.seed=options.seed;
    fitOptions.n_starts=options.scan_n_starts;
    fitOptions.use_fmincon=true;
    fitOptions.fallback_on_error=true;
    fitOptions.display='off';
    fitOptions.max_iterations=options.scan_max_iterations;
    fitOptions.max_function_evaluations= ...
        options.max_function_evaluations;
    fitOptions.optimality_tolerance=1e-8;
    fitOptions.step_tolerance=1e-10;
    fitOptions.function_tolerance=1e-8;
    fitOptions.ordering_gap=options.ordering_gap;
    fitOptions.penalty=options.penalty;
    fitOptions.zero_policy=options.zero_policy;
    fitOptions.state_floor=options.state_floor;
    fitOptions.max_trim_fraction=options.max_trim_fraction;
    fitOptions.max_standardized_drift=options.max_standardized_drift;
end

function weights = informationWeights(criterion)
    finite=isfinite(criterion);
    weights=zeros(size(criterion));
    if any(finite)
        delta=criterion(finite)-min(criterion(finite));
        raw=exp(-0.5.*delta);
        weights(finite)=raw./sum(raw);
    end
end

function text = parameterString(names,theta)
    pieces=cell(1,numel(theta));
    for q=1:numel(theta)
        pieces{q}=sprintf('%s=%.8g',names{q},theta(q));
    end
    text=string(strjoin(pieces,', '));
end

function value = formatNumber(x)
    if isinf(x)
        value='Inf';
    elseif isnan(x)
        value='NaN';
    else
        value=sprintf('%.6g',x);
    end
end

function profile = emptyProfile()
    profile=struct('model_id','','c_hat',NaN,'c_ci_low',NaN, ...
        'c_ci_high',NaN,'confidence',NaN,'critical_LR',NaN, ...
        'includes_zero',false,'upper_bounded',false, ...
        'crowding_detectable',false,'reliable',false,'status',"", ...
        'n_finite',0,'K_hat',NaN, ...
        'K_supported_low',NaN,'K_supported_high',NaN, ...
        'c_grid',[],'nll',[],'likelihood_ratio',[], ...
        'parameters',[],'exitflag',[],'best_nll',Inf, ...
        'best_parameters',[],'baseline_nll',Inf);
end

function fit = emptyFit()
    fit=struct('model_id','','model_name','','gamma_mode','', ...
        'logistic_parameterization','','parameter_names',{{}}, ...
        'parameters',[],'lower_bounds',[],'upper_bounds',[], ...
        'bound_hits',struct(),'nll',Inf,'logLik',-Inf,'AIC',Inf, ...
        'AICc',Inf,'BIC',Inf,'k',NaN,'n_transitions',NaN, ...
        'n_transitions_total',NaN,'likelihood_method','', ...
        'likelihood_class','','approximation_order',NaN, ...
        'zero_policy','','n_excluded_nonpositive',NaN, ...
        'likelihood_details',struct(),'optimizer','', ...
        'optimization_toolbox_available',false, ...
        'symbolic_toolbox_available',false,'exitflag',-99, ...
        'output',struct(),'converged',false,'elapsed_seconds',NaN, ...
        'seed',NaN,'n_starts',NaN,'best_start_index',NaN, ...
        'start_points',[],'all_nll',[],'all_exitflags',[], ...
        'all_parameters',[],'all_outputs',{{}},'matlab_release','');
end
