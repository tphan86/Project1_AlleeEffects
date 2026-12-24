function results = run_johnson_style_moments(userOptions)
%RUN_JOHNSON_STYLE_MOMENTS Johnson-style grouped-moment benchmark.
%
% Prompt 10, Part 4. Use the same 114 N0={2,4,10} wells as Part 3, but fit
% observed means and variances rather than individual transitions. This is
% a Johnson-style methodology benchmark, not an exact Johnson replication:
% the ten candidates are SDE diffusions and do not separate birth and death.
%
% Authorized outputs:
%   outputs/fullgrid_johnson_subset_moment_summary.mat
%   outputs/fullgrid_johnson_subset_moment_summary.csv
%   figures/uncertainty/johnson_subset_moments/*.png, *.pdf

    if nargin<1 || isempty(userOptions), userOptions=struct(); end
    options=defaults(userOptions);
    thisDir=fileparts(mfilename('fullpath'));
    phase2Root=fullfile(thisDir,'..','..');
    addpath(fullfile(phase2Root,'code','models'));
    addpath(fullfile(phase2Root,'code','likelihood'));
    addpath(fullfile(phase2Root,'code','analysis'));

    processedFile=fullfile(phase2Root,'data','processed','bt474_clean.mat');
    transitionFile=fullfile(phase2Root,'outputs', ...
        'fullgrid_johnson_subset_transition_summary.mat');
    outputFile=fullfile(phase2Root,'outputs', ...
        'fullgrid_johnson_subset_moment_summary.mat');
    csvFile=fullfile(phase2Root,'outputs', ...
        'fullgrid_johnson_subset_moment_summary.csv');
    figureDir=fullfile(phase2Root,'figures','uncertainty', ...
        'johnson_subset_moments');
    assert(isfile(processedFile) && isfile(transitionFile), ...
        'run_johnson_style_moments:missingInputs', ...
        'Processed data and completed Prompt 10 Part 3 are required.');
    if ~isfolder(figureDir), mkdir(figureDir); end

    if options.reuse_saved_results && isfile(outputFile)
        saved=load(outputFile);
        status=getSavedStatus(saved);
        assert(~isempty(status) && status.complete, ...
            'run_johnson_style_moments:incompleteSaved', ...
            'The saved Part-4 archive is incomplete.');
        assert(isfield(saved,'gammaProfiles') && ...
            all(arrayfun(@profileComplete,saved.gammaProfiles)), ...
            'Saved results do not yet contain complete gamma profiles.');
        figureFiles=makeFigures(saved.primarySummary,saved.weightingSummary, ...
            saved.validationSummary,saved.methodComparison,saved.momentData, ...
            saved.primaryFits,saved.gammaProfiles,figureDir);
        results=assembleResults(saved,outputFile,csvFile,figureFiles);
        fprintf('Regenerated %d Part-4 figure files from saved results.\n', ...
            numel(figureFiles));
        return
    end

    data=load(processedFile,'raw','meta','diagnostics');
    [momentData,momentAudit]=buildGroupedMomentData(data, ...
        options.grouped_data_options);
    transition=load(transitionFile,'fits','registry','modelIDs', ...
        'analysisStatus','subsetAudit','subsetSummary','provenance');
    assert(transition.analysisStatus.complete);
    registry=getModelRegistry('layer3','c');
    modelIDs=string({registry.model_id}).';
    assert(isequal(modelIDs,string(transition.modelIDs(:))));

    [primaryFits,weightingFits,gammaProfiles,analysisStatus]=initializeState( ...
        outputFile,modelIDs,options);
    provenance=makeProvenance(processedFile,transitionFile,momentAudit,options);
    saveCheckpoint(outputFile,registry,modelIDs,primaryFits,weightingFits, ...
        gammaProfiles,momentData,momentAudit,options,provenance,analysisStatus);

    fprintf('\n============================================================\n');
    fprintf('PROMPT 10 PART 4: Johnson-style grouped moments\n');
    fprintf('114 wells; N0={2,4,10}; zeros included in summaries\n');
    fprintf('%d moment rows; %d equal-weight Gaussian components\n', ...
        momentAudit.n_likelihood_rows,momentAudit.n_gaussian_components);
    fprintf('Primary predictor: second-order Gaussian closure, RK4 dt=%g h\n', ...
        options.closure_step_hours);
    fprintf('This is not an exact Johnson birth-death replication.\n');
    fprintf('============================================================\n');
    disp(momentAudit.by_initial_condition);

    for q=1:10
        if ~isempty(primaryFits{q}), continue; end
        model=registry(q); id=modelIDs(q);
        transitionFit=findTransitionFit(transition,id);
        starts=buildStarts(model,transitionFit,options.primary_n_starts, ...
            options.seed+100*q);
        fprintf(['\nEqual-weight grouped fit %s (%d parameters; %d starts; ', ...
            '%d-basin polish) ...\n'],id,model.number_of_parameters, ...
            size(starts,1),options.primary_polish_starts);
        fit=stagedFitGrouped(model,momentData,starts,1,1,options, ...
            options.seed+100*q);
        primaryFits{q}=fit;
        weightingFits{options.equal_weight_index,q}=fit;
        analysisStatus.primary_fit_complete(q)=true;
        analysisStatus.weight_fit_complete(options.equal_weight_index,q)=true;
        analysisStatus.last_completed="equal-weight fit "+id;
        analysisStatus.updated=datetime('now','TimeZone','local');
        saveCheckpoint(outputFile,registry,modelIDs,primaryFits,weightingFits, ...
            gammaProfiles,momentData,momentAudit,options,provenance,analysisStatus);
        fprintf(['  NLL %.7g; gamma %.6f; zRMSE mean %.3f, variance ', ...
            '%.3f; %s\n'],fit.nll,parameterValue(fit,'gamma'), ...
            fit.likelihood_details.mean_standardized_rmse, ...
            fit.likelihood_details.variance_standardized_rmse, ...
            biologicalRegion(model,fit));
    end

    % Prespecified relative-weight sensitivity. Equal weight was fitted above;
    % the 0.5 and 2 variance-weight cases start from the equal-weight optimum
    % plus transition-fit and perturbed starts.
    for w=1:numel(options.variance_weights)
        if w==options.equal_weight_index, continue; end
        varianceWeight=options.variance_weights(w);
        fprintf('\n--- Variance-weight sensitivity: mean 1, variance %g ---\n', ...
            varianceWeight);
        for q=1:10
            if ~isempty(weightingFits{w,q}), continue; end
            model=registry(q); id=modelIDs(q);
            transitionFit=findTransitionFit(transition,id);
            starts=buildSensitivityStarts(model,primaryFits{q}, ...
                transitionFit,options.sensitivity_n_starts, ...
                options.seed+1000*w+q);
            fit=fitGroupedModel(model,momentData,starts,1,varianceWeight, ...
                options.sensitivity_max_iterations, ...
                options.sensitivity_max_evaluations,options, ...
                options.seed+1000*w+q);
            weightingFits{w,q}=fit;
            analysisStatus.weight_fit_complete(w,q)=true;
            analysisStatus.last_completed=sprintf( ...
                'weight %.3g fit %s',varianceWeight,id);
            analysisStatus.updated=datetime('now','TimeZone','local');
            saveCheckpoint(outputFile,registry,modelIDs,primaryFits, ...
                weightingFits,gammaProfiles,momentData,momentAudit,options, ...
                provenance,analysisStatus);
            fprintf('  %s: NLL %.7g; gamma %.6f; %s\n',id,fit.nll, ...
                parameterValue(fit,'gamma'),biologicalRegion(model,fit));
        end
    end

    % Formal profile-likelihood intervals for gamma. These use the
    % chi-square(1) cutoff as a conventional composite-likelihood interval;
    % Part 5 will check calibration with a whole-well bootstrap.
    for q=1:10
        if profileComplete(gammaProfiles(q)), continue; end
        model=registry(q); fit=primaryFits{q}; id=modelIDs(q);
        fprintf('\nGrouped gamma profile %s ...\n',id);
        profile=profileGammaGrouped(model,fit,momentData,options);
        if profile.best_nll<fit.nll-options.profile_improvement_tolerance
            fprintf(['  Profile found a lower NLL (%.7g versus %.7g); ', ...
                'polishing unrestricted fit.\n'],profile.best_nll,fit.nll);
            starts=uniqueStarts([profile.best_parameters;fit.parameters],model);
            fit=fitGroupedModel(model,momentData,starts,1,1, ...
                options.primary_polish_max_iterations, ...
                options.primary_polish_max_evaluations,options, ...
                options.seed+9000+q);
            primaryFits{q}=fit;
            weightingFits{options.equal_weight_index,q}=fit;
            profile=profileGammaGrouped(model,fit,momentData,options);
        end
        gammaProfiles(q)=profile;
        analysisStatus.profile_complete(q)=true;
        analysisStatus.complete=false;
        analysisStatus.last_completed="gamma profile "+id;
        analysisStatus.updated=datetime('now','TimeZone','local');
        saveCheckpoint(outputFile,registry,modelIDs,primaryFits,weightingFits, ...
            gammaProfiles,momentData,momentAudit,options,provenance, ...
            analysisStatus);
        fprintf('  gamma %.6f, formal 95%% profile [%s, %s], %s\n', ...
            profile.gamma_hat,formatNumber(profile.ci_low), ...
            formatNumber(profile.ci_high),profile.status);
    end

    primarySummary=summarizePrimary(registry,primaryFits,gammaProfiles);
    weightingSummary=summarizeWeighting( ...
        registry,weightingFits,options);
    methodComparison=buildMethodComparison( ...
        primarySummary,transition.subsetSummary);
    validationSummary=validateMomentPrediction( ...
        registry,primaryFits,momentData,options);
    conclusion=buildConclusion(primarySummary,weightingSummary, ...
        validationSummary,methodComparison,options);
    analysisStatus.complete=true;
    analysisStatus.last_completed="complete";
    analysisStatus.updated=datetime('now','TimeZone','local');
    provenance.completed=analysisStatus.updated;

    writetable(methodComparison,csvFile);
    figureFiles=makeFigures(primarySummary,weightingSummary, ...
        validationSummary,methodComparison,momentData,primaryFits, ...
        gammaProfiles,figureDir);
    save(outputFile,'registry','modelIDs','primaryFits','weightingFits', ...
        'gammaProfiles', ...
        'momentData','momentAudit','primarySummary','weightingSummary', ...
        'validationSummary','methodComparison','conclusion','options','provenance', ...
        'analysisStatus','figureFiles','-v7.3');
    validateFinalArtifacts(outputFile,csvFile,figureFiles,primarySummary, ...
        weightingSummary,validationSummary,methodComparison,momentData,momentAudit, ...
        primaryFits,weightingFits,gammaProfiles,options);

    saved=load(outputFile);
    results=assembleResults(saved,outputFile,csvFile,figureFiles);
    displaySummary(primarySummary,validationSummary, ...
        methodComparison,conclusion);
    fprintf('Saved %s\nSaved %s\n',outputFile,csvFile);
end

% =========================================================================
% Configuration, checkpoint, and provenance
% =========================================================================

function options=defaults(user)
    options=struct( ...
        'seed',20260804, ...
        'primary_n_starts',12, ...
        'primary_screen_max_iterations',35, ...
        'primary_screen_max_evaluations',350, ...
        'primary_polish_starts',3, ...
        'primary_polish_max_iterations',200, ...
        'primary_polish_max_evaluations',2500, ...
        'sensitivity_n_starts',4, ...
        'sensitivity_max_iterations',120, ...
        'sensitivity_max_evaluations',1500, ...
        'variance_weights',[0.5 1 2], ...
        'equal_weight_index',2, ...
        'closure_step_hours',4, ...
        'validation_step_hours',2, ...
        'mc_paths',2000, ...
        'mc_step_hours',0.5, ...
        'mc_seed',20260804, ...
        'profile_points',9, ...
        'profile_optimizer_starts',1, ...
        'profile_max_iterations',60, ...
        'profile_max_evaluations',500, ...
        'profile_confidence',0.95, ...
        'profile_improvement_tolerance',1e-4, ...
        'ordering_gap',1e-8, ...
        'penalty',1e100, ...
        'support_delta_AICc',6, ...
        'resume_checkpoint',true, ...
        'reuse_saved_results',false, ...
        'grouped_data_options',struct('initial_conditions',[2 4 10]));
    names=fieldnames(user);
    for q=1:numel(names), options.(names{q})=user.(names{q}); end
    assert(options.variance_weights(options.equal_weight_index)==1);
end

function [primaryFits,weightingFits,profiles,status]=initializeState( ...
        outputFile,modelIDs,options)
    primaryFits=cell(10,1);
    weightingFits=cell(numel(options.variance_weights),10);
    profiles=repmat(emptyGammaProfile(),10,1);
    status=struct('complete',false,'primary_fit_complete',false(10,1), ...
        'weight_fit_complete',false(numel(options.variance_weights),10), ...
        'profile_complete',false(10,1), ...
        'last_completed',"initialized", ...
        'updated',datetime('now','TimeZone','local'));
    if options.resume_checkpoint && isfile(outputFile)
        saved=load(outputFile);
        savedStatus=getSavedStatus(saved);
        if ~isempty(savedStatus) && isfield(saved,'modelIDs') && ...
                isequal(string(saved.modelIDs(:)),modelIDs)
            if isfield(saved,'primaryFits'), primaryFits=saved.primaryFits; end
            if isfield(saved,'weightingFits')
                weightingFits=saved.weightingFits;
            end
            if isfield(saved,'gammaProfiles')
                profiles=saved.gammaProfiles;
            end
            status=savedStatus;
            if ~isfield(status,'profile_complete')
                status.profile_complete=arrayfun(@profileComplete,profiles);
            end
            if ~all(status.profile_complete), status.complete=false; end
            fprintf('Resuming Part-4 checkpoint: %s.\n',status.last_completed);
        end
    end
end

function status=getSavedStatus(saved)
    if isfield(saved,'analysisStatus')
        status=saved.analysisStatus;
    elseif isfield(saved,'analysis_status')
        status=saved.analysis_status;
    else
        status=[];
    end
end

function provenance=makeProvenance(processedFile,transitionFile,audit,options)
    provenance=struct();
    provenance.analysis_role= ...
        "secondary sensitivity C: Johnson subset, grouped moments";
    provenance.benchmark_label="Johnson-style methodology benchmark";
    provenance.exact_replication=false;
    provenance.created=datetime('now','TimeZone','local');
    provenance.processed_data_file=string(processedFile);
    provenance.transition_analysis_file=string(transitionFile);
    provenance.n_wells=audit.n_wells;
    provenance.n_moment_rows=audit.n_likelihood_rows;
    provenance.n_gaussian_components=audit.n_gaussian_components;
    provenance.zero_policy=audit.zero_policy;
    provenance.sampling_variance_method=audit.sampling_variance_method;
    provenance.primary_weights=struct('mean',1,'variance',1);
    provenance.variance_weight_sensitivity=options.variance_weights;
    provenance.predictor= ...
        "second-order Gaussian moment closure; fixed-step RK4";
    provenance.johnson_difference=[ ...
        "our SDE models do not separate birth and death"; ...
        "our tau is diffusion amplitude, not Johnson's shape parameter"; ...
        "our moment predictions come from the diffusion closure, not Johnson birth-death equations"];
    provenance.matlab_version=version;
    provenance.matlab_release=version('-release');
end

function saveCheckpoint(file,registry,modelIDs,primaryFits,weightingFits, ...
        gammaProfiles,momentData,momentAudit,options,provenance,analysisStatus)
    save(file,'registry','modelIDs','primaryFits','weightingFits', ...
        'gammaProfiles','momentData','momentAudit','options','provenance', ...
        'analysisStatus','-v7.3');
end

% =========================================================================
% Reproducible multistart fitting
% =========================================================================

function fit=stagedFitGrouped(model,momentData,starts,meanWeight, ...
        varianceWeight,options,seed)
    screen=fitGroupedModel(model,momentData,starts,meanWeight, ...
        varianceWeight,options.primary_screen_max_iterations, ...
        options.primary_screen_max_evaluations,options,seed);
    finite=isfinite(screen.all_nll) & screen.all_nll<options.penalty;
    candidates=screen.all_parameters(finite,:);
    values=screen.all_nll(finite);
    if isempty(candidates)
        fit=screen; fit.staged_fitting=true;
        fit.staged_polish_starts=0; return
    end
    [~,order]=sort(values);
    candidates=uniqueStarts([screen.parameters;candidates(order,:)],model);
    candidates=candidates(1:min(options.primary_polish_starts, ...
        size(candidates,1)),:);
    polish=fitGroupedModel(model,momentData,candidates,meanWeight, ...
        varianceWeight,options.primary_polish_max_iterations, ...
        options.primary_polish_max_evaluations,options,seed+5000);
    if polish.nll<=screen.nll, fit=polish; else, fit=screen; end
    fit.staged_fitting=true;
    fit.staged_n_starts_total=size(starts,1);
    fit.staged_polish_starts=size(candidates,1);
    fit.screening_best_nll=screen.nll;
    fit.polishing_best_nll=polish.nll;
    fit.screening_all_nll=screen.all_nll;
end

function fit=fitGroupedModel(model,momentData,starts,meanWeight, ...
        varianceWeight,maxIterations,maxEvaluations,options,seed)
    lb=double(model.lower_bounds(:).'); ub=double(model.upper_bounds(:).');
    starts=uniqueStarts(starts,model);
    groupedOptions=groupedLikelihoodOptions( ...
        meanWeight,varianceWeight,options);
    objective=@(theta) safeGroupedObjective( ...
        theta,momentData,model,groupedOptions,options.penalty);
    [Aineq,bineq]=hyperConstraint(model,options.ordering_gap);
    useFmincon=~isempty(which('fmincon'));
    nStarts=size(starts,1); allNLL=inf(nStarts,1);
    allExitFlags=-99*ones(nStarts,1);
    allParameters=nan(nStarts,numel(lb)); allOutputs=cell(nStarts,1);
    startClock=tic;
    for s=1:nStarts
        theta0=starts(s,:);
        try
            if useFmincon
                solverOptions=optimoptions('fmincon','Algorithm','sqp', ...
                    'Display','off','MaxIterations',maxIterations, ...
                    'MaxFunctionEvaluations',maxEvaluations, ...
                    'OptimalityTolerance',1e-6,'StepTolerance',1e-9, ...
                    'FunctionTolerance',1e-7);
                [theta,nll,exitflag,output]=fmincon(objective,theta0, ...
                    Aineq,bineq,[],[],lb,ub,[],solverOptions);
            else
                pairs=hyperPairs(model);
                transformOptions=struct('ordered_pairs',pairs, ...
                    'ordering_gap',options.ordering_gap);
                z0=transformParameters(theta0,lb,ub, ...
                    'to_unbounded',transformOptions);
                fun=@(z) objective(transformParameters(z,lb,ub, ...
                    'to_bounded',transformOptions));
                solverOptions=optimset('Display','off','MaxIter',maxIterations, ...
                    'MaxFunEvals',maxEvaluations,'TolX',1e-9,'TolFun',1e-7);
                [z,nll,exitflag,output]=fminsearch(fun,z0,solverOptions);
                theta=transformParameters(z,lb,ub, ...
                    'to_bounded',transformOptions);
            end
        catch ME
            theta=theta0; nll=options.penalty; exitflag=-99;
            output=struct('failure',ME.message);
        end
        allNLL(s)=nll; allExitFlags(s)=exitflag;
        allParameters(s,:)=theta; allOutputs{s}=output;
    end
    [~,best]=min(allNLL); theta=allParameters(best,:);
    [nll,details]=negLogLikGroupedMoments( ...
        theta,momentData,model,groupedOptions);
    k=model.number_of_parameters; n=details.n_components;
    logLik=-nll; AIC=2*k-2*logLik;
    if n>k+1, AICc=AIC+2*k*(k+1)/(n-k-1); else, AICc=Inf; end
    BIC=k*log(n)-2*logLik;
    tolerance=1e-6.*max(1,ub-lb);
    lowerHit=theta-lb<=tolerance; upperHit=ub-theta<=tolerance;
    fit=struct('model_id',model.model_id,'model_name',model.model_name, ...
        'parameter_names',{model.parameter_names},'parameters',theta, ...
        'lower_bounds',lb,'upper_bounds',ub, ...
        'bound_hits',struct('lower',lowerHit,'upper',upperHit, ...
        'any',any(lowerHit|upperHit)),'nll',nll,'logLik',logLik, ...
        'AIC',AIC,'AICc',AICc,'BIC',BIC,'k',k, ...
        'n_moment_rows',details.n_rows,'n_components',n, ...
        'likelihood_method','Gaussian grouped moments', ...
        'likelihood_class','Johnson-style composite likelihood', ...
        'weight_mean',meanWeight,'weight_variance',varianceWeight, ...
        'likelihood_details',details,'optimizer', ...
        conditionalString(useFmincon,'fmincon SQP','transformed fminsearch'), ...
        'exitflag',allExitFlags(best),'output',allOutputs{best}, ...
        'converged',allExitFlags(best)>0 && nll<options.penalty, ...
        'elapsed_seconds',toc(startClock),'seed',seed, ...
        'n_starts',nStarts,'best_start_index',best, ...
        'start_points',starts,'all_nll',allNLL, ...
        'all_exitflags',allExitFlags,'all_parameters',allParameters, ...
        'all_outputs',{allOutputs});
end

function value=safeGroupedObjective(theta,momentData,model,groupedOptions,penalty)
    try
        value=negLogLikGroupedMoments(theta,momentData,model,groupedOptions);
        if ~isfinite(value) || ~isreal(value), value=penalty; end
    catch
        value=penalty;
    end
end

function groupedOptions=groupedLikelihoodOptions(meanWeight,varianceWeight,options)
    groupedOptions=struct('weight_mean',meanWeight, ...
        'weight_variance',varianceWeight,'penalty',options.penalty, ...
        'prediction_options',struct('method','closure', ...
        'closure_step_hours',options.closure_step_hours));
end

function starts=buildStarts(model,transitionFit,targetCount,seed)
    starts=[transitionFit.parameters;model.default_initial_guess];
    gammaIndex=find(strcmp(model.parameter_names,'gamma'),1);
    for gamma=[0.5 0.625 0.75 1]
        row=transitionFit.parameters; row(gammaIndex)=gamma;
        starts(end+1,:)=row; %#ok<AGROW>
    end
    AIndex=find(strcmp(model.parameter_names,'A'),1);
    if ~isempty(AIndex) && strcmp(model.allee_type,'strong_weak')
        for A=[-10 -3 0 3]
            row=transitionFit.parameters; row(AIndex)=A;
            starts(end+1,:)=row; %#ok<AGROW>
        end
    end
    starts=expandStarts(starts,model,targetCount,seed);
end

function starts=buildSensitivityStarts(model,primaryFit,transitionFit, ...
        targetCount,seed)
    starts=[primaryFit.parameters;transitionFit.parameters; ...
        model.default_initial_guess];
    starts=expandStarts(starts,model,targetCount,seed);
end

function starts=expandStarts(starts,model,targetCount,seed)
    starts=uniqueStarts(starts,model);
    lb=double(model.lower_bounds(:).'); ub=double(model.upper_bounds(:).');
    pairs=hyperPairs(model);
    transformOptions=struct('ordered_pairs',pairs,'ordering_gap',1e-8);
    rng(seed,'twister'); base=starts; attempt=0;
    while size(starts,1)<targetCount && attempt<30*targetCount
        attempt=attempt+1;
        row=base(mod(attempt-1,size(base,1))+1,:);
        z=transformParameters(row,lb,ub,'to_unbounded',transformOptions);
        scale=0.25+0.12*mod(attempt,6);
        z=z+scale.*randn(size(z));
        starts(end+1,:)=transformParameters(z,lb,ub, ...
            'to_bounded',transformOptions); %#ok<AGROW>
        starts=uniqueStarts(starts,model);
    end
    starts=starts(1:min(targetCount,size(starts,1)),:);
end

function starts=uniqueStarts(starts,model)
    lb=double(model.lower_bounds(:).'); ub=double(model.upper_bounds(:).');
    pairs=hyperPairs(model);
    transformOptions=struct('ordered_pairs',pairs,'ordering_gap',1e-8);
    cleaned=zeros(size(starts));
    for q=1:size(starts,1)
        row=min(max(starts(q,:),lb),ub);
        z=transformParameters(row,lb,ub,'to_unbounded',transformOptions);
        cleaned(q,:)=transformParameters(z,lb,ub, ...
            'to_bounded',transformOptions);
    end
    [~,keep]=unique(round(cleaned,11,'significant'),'rows','stable');
    starts=cleaned(sort(keep),:);
end

% =========================================================================
% Formal grouped-likelihood profile for gamma
% =========================================================================

function profile=profileGammaGrouped(model,fit,momentData,options)
    gammaIndex=find(strcmp(model.parameter_names,'gamma'),1);
    gammaHat=fit.parameters(gammaIndex);
    coarseGrid=linspace(0.5,1,options.profile_points).';
    if gammaHat<=0.500001
        localGrid=0.5+[0;5e-5;1e-4;2.5e-4;5e-4;1e-3; ...
            2.5e-3;5e-3;1e-2;2e-2;4e-2];
    elseif gammaHat>=0.999999
        localGrid=1-[4e-2;2e-2;1e-2;5e-3;2.5e-3;1e-3; ...
            5e-4;2.5e-4;1e-4;5e-5;0];
    else
        localGrid=gammaHat+[-0.02;-0.015;-0.01;-0.0075;-0.005; ...
            -0.0025;0;0.0025;0.005;0.0075;0.01;0.015;0.02];
    end
    grid=unique(round(min(max([coarseGrid;localGrid;gammaHat;0.5;1], ...
        0.5),1),12));
    n=numel(grid); nll=inf(n,1);
    theta=nan(n,numel(fit.parameters)); exitflag=-99*ones(n,1);
    [~,order]=sort(abs(grid-gammaHat)); warm=fit.parameters;
    for s=1:n
        j=order(s);
        fprintf('    gamma point %d/%d: %.7f\n',s,n,grid(j));
        starts=uniqueStarts([warm;fit.parameters],model);
        [theta(j,:),nll(j),exitflag(j)]=fitAtFixedGammaGrouped( ...
            model,momentData,grid(j),starts,options);
        if isfinite(nll(j)) && nll(j)<options.penalty, warm=theta(j,:); end
    end
    [bestNLL,bestIndex]=min(nll); baseline=min(fit.nll,bestNLL);
    likelihoodRatio=2.*max(0,nll-baseline);
    critical=chiSquareOneCritical(options.profile_confidence);
    [componentLow,componentHigh,leftResolved,rightResolved,componentMask]= ...
        connectedProfileInterval(grid,likelihoodRatio,gammaHat,critical);
    improved=bestNLL<fit.nll-options.profile_improvement_tolerance;
    allComponentValid=all(isfinite(nll(componentMask)) & ...
        nll(componentMask)<options.penalty);
    reliable=leftResolved && rightResolved && allComponentValid && ...
        fit.converged && ~improved;
    if improved
        ciLow=NaN; ciHigh=NaN;
        status="unreliable: profile improved unrestricted fit";
    else
        ciLow=componentLow; ciHigh=componentHigh;
        if ~fit.converged
            status="unreliable: unrestricted optimizer did not converge";
        elseif ~allComponentValid
            status="unreliable: invalid likelihood point in connected set";
        elseif gammaHat<=0.500001
            status="resolved one-sided interval at demographic boundary";
        elseif gammaHat>=0.999999
            status="resolved one-sided interval at environmental boundary";
        elseif leftResolved && rightResolved
            status="resolved";
        else
            status="unreliable: profile confidence set unresolved";
        end
    end
    profile=emptyGammaProfile();
    profile.model_id=string(model.model_id);
    profile.gamma_hat=gammaHat; profile.ci_low=ciLow;
    profile.ci_high=ciHigh; profile.component_low=componentLow;
    profile.component_high=componentHigh;
    profile.confidence=options.profile_confidence;
    profile.critical_LR=critical;
    profile.at_lower_bound=gammaHat<=0.500001;
    profile.at_upper_bound=gammaHat>=0.999999;
    profile.reliable=reliable; profile.status=status;
    profile.grid=grid; profile.nll=nll;
    profile.likelihood_ratio=likelihoodRatio;
    profile.parameters=theta; profile.exitflag=exitflag;
    profile.connected_component=componentMask;
    profile.best_nll=bestNLL;
    profile.best_parameters=theta(bestIndex,:);
    profile.baseline_nll=baseline;
    profile.calibration_note= ...
        "formal chi-square(1) composite-likelihood profile; "+ ...
        "whole-well bootstrap calibration is deferred to Part 5";
end

function [thetaBest,nllBest,exitBest]=fitAtFixedGammaGrouped( ...
        model,momentData,gammaValue,starts,options)
    gammaIndex=find(strcmp(model.parameter_names,'gamma'),1);
    lb=double(model.lower_bounds(:).'); ub=double(model.upper_bounds(:).');
    groupedOptions=groupedLikelihoodOptions(1,1,options);
    objective=@(theta) safeGroupedObjective( ...
        theta,momentData,model,groupedOptions,options.penalty);
    starts(:,gammaIndex)=gammaValue;
    initialNLL=inf(size(starts,1),1);
    thetaBest=starts(1,:); nllBest=Inf; exitBest=-99;
    for q=1:size(starts,1)
        starts(q,:)=min(max(starts(q,:),lb),ub);
        starts(q,gammaIndex)=gammaValue;
        initialNLL(q)=objective(starts(q,:));
        if isfinite(initialNLL(q)) && initialNLL(q)<nllBest
            thetaBest=starts(q,:); nllBest=initialNLL(q); exitBest=0;
        end
    end
    [~,runOrder]=sort(initialNLL);
    runOrder=runOrder(1:min(options.profile_optimizer_starts, ...
        numel(runOrder)));
    if ~isempty(which('fmincon'))
        Aeq=zeros(1,numel(lb)); Aeq(gammaIndex)=1; beq=gammaValue;
        [Aineq,bineq]=hyperConstraint(model,options.ordering_gap);
        solverOptions=optimoptions('fmincon','Algorithm','sqp', ...
            'Display','off','MaxIterations',options.profile_max_iterations, ...
            'MaxFunctionEvaluations',options.profile_max_evaluations, ...
            'OptimalityTolerance',1e-6,'StepTolerance',1e-9, ...
            'FunctionTolerance',1e-7);
        for q=runOrder(:).'
            theta0=starts(q,:); theta0(gammaIndex)=gammaValue;
            try
                [theta,nll,exitflag]=fmincon(objective,theta0, ...
                    Aineq,bineq,Aeq,beq,lb,ub,[],solverOptions);
            catch
                theta=theta0; nll=options.penalty; exitflag=-99;
            end
            if isfinite(nll) && nll<nllBest
                thetaBest=theta(:).'; nllBest=nll; exitBest=exitflag;
            end
        end
    else
        free=setdiff(1:numel(lb),gammaIndex,'stable');
        pairs=adjustedHyperPairs(model,free);
        transformOptions=struct('ordered_pairs',pairs, ...
            'ordering_gap',options.ordering_gap);
        solverOptions=optimset('Display','off', ...
            'MaxIter',options.profile_max_iterations, ...
            'MaxFunEvals',options.profile_max_evaluations, ...
            'TolX',1e-9,'TolFun',1e-7);
        for q=runOrder(:).'
            theta0=starts(q,:); theta0(gammaIndex)=gammaValue;
            z0=transformParameters(theta0(free),lb(free),ub(free), ...
                'to_unbounded',transformOptions);
            fun=@(z) fixedGammaGroupedObjective(z,theta0,gammaIndex, ...
                gammaValue,free,lb,ub,transformOptions,objective);
            try
                [z,nll,exitflag]=fminsearch(fun,z0,solverOptions);
                theta=theta0;
                theta(free)=transformParameters(z,lb(free),ub(free), ...
                    'to_bounded',transformOptions);
                theta(gammaIndex)=gammaValue;
            catch
                theta=theta0; nll=options.penalty; exitflag=-99;
            end
            if isfinite(nll) && nll<nllBest
                thetaBest=theta; nllBest=nll; exitBest=exitflag;
            end
        end
    end
end

function value=fixedGammaGroupedObjective(z,theta,gammaIndex, ...
        gammaValue,free,lb,ub,transformOptions,objective)
    theta(free)=transformParameters(z,lb(free),ub(free), ...
        'to_bounded',transformOptions);
    theta(gammaIndex)=gammaValue;
    value=objective(theta);
end

function [low,high,leftResolved,rightResolved,componentMask]= ...
        connectedProfileInterval(grid,likelihoodRatio,estimate,critical)
    [~,center]=min(abs(grid-estimate));
    if likelihoodRatio(center)>critical, [~,center]=min(likelihoodRatio); end
    accepted=isfinite(likelihoodRatio) & likelihoodRatio<=critical;
    leftIndex=center;
    while leftIndex>1 && accepted(leftIndex-1), leftIndex=leftIndex-1; end
    rightIndex=center;
    while rightIndex<numel(grid) && accepted(rightIndex+1)
        rightIndex=rightIndex+1;
    end
    componentMask=false(size(grid));
    componentMask(leftIndex:rightIndex)=true;
    if leftIndex==1
        low=grid(1); leftResolved=abs(grid(1)-0.5)<1e-12;
    else
        low=linearCrossing(grid(leftIndex-1:leftIndex), ...
            likelihoodRatio(leftIndex-1:leftIndex),critical);
        leftResolved=true;
    end
    if rightIndex==numel(grid)
        high=grid(end); rightResolved=abs(grid(end)-1)<1e-12;
    else
        high=linearCrossing(grid(rightIndex:rightIndex+1), ...
            likelihoodRatio(rightIndex:rightIndex+1),critical);
        rightResolved=true;
    end
end

function value=linearCrossing(x,y,target)
    if any(~isfinite(y))
        value=x(find(isfinite(y),1,'first'));
    elseif abs(diff(y))<eps
        value=mean(x);
    else
        value=x(1)+(target-y(1))*diff(x)/diff(y);
    end
    value=max(min(value,max(x)),min(x));
end

% =========================================================================
% Summaries and interpretation
% =========================================================================

function summary=summarizePrimary(registry,fits,profiles)
    n=10; model_id=strings(n,1); model_name=strings(n,1);
    growth_type=strings(n,1); allee_type=strings(n,1);
    number_of_parameters=zeros(n,1); n_moment_rows=zeros(n,1);
    n_gaussian_components=zeros(n,1); logLik=zeros(n,1);
    AIC=zeros(n,1); AICc=zeros(n,1); BIC=zeros(n,1);
    gamma=nan(n,1); tau=nan(n,1); r=nan(n,1); c=nan(n,1); K=nan(n,1);
    strong_threshold=nan(n,1); weak_scale=nan(n,1);
    hyper_threshold_1=nan(n,1); hyper_threshold_2=nan(n,1);
    mean_component_nll=nan(n,1); variance_component_nll=nan(n,1);
    mean_standardized_rmse=nan(n,1); variance_standardized_rmse=nan(n,1);
    converged=false(n,1); bound_hit=false(n,1); bound_parameters=strings(n,1);
    prediction_valid=false(n,1); reported_fit_reliable=false(n,1);
    biological_region=strings(n,1); cooperation_present=false(n,1);
    parameters=strings(n,1); gamma_CI_low=nan(n,1); gamma_CI_high=nan(n,1);
    gamma_profile_component_low=nan(n,1);
    gamma_profile_component_high=nan(n,1);
    gamma_profile_reliable=false(n,1); gamma_profile_status=strings(n,1);
    gamma_profile_at_lower_bound=false(n,1);
    gamma_profile_at_upper_bound=false(n,1);
    for q=1:n
        fit=fits{q}; model=registry(q); details=fit.likelihood_details;
        model_id(q)=string(model.model_id); model_name(q)=string(model.model_name);
        growth_type(q)=string(model.growth_type); allee_type(q)=string(model.allee_type);
        number_of_parameters(q)=fit.k; n_moment_rows(q)=fit.n_moment_rows;
        n_gaussian_components(q)=fit.n_components; logLik(q)=fit.logLik;
        AIC(q)=fit.AIC; AICc(q)=fit.AICc; BIC(q)=fit.BIC;
        gamma(q)=parameterValue(fit,'gamma'); tau(q)=optionalParameter(fit,'tau');
        r(q)=optionalParameter(fit,'r'); c(q)=optionalParameter(fit,'c');
        strong_threshold(q)=optionalParameter(fit,'A');
        weak_scale(q)=optionalParameter(fit,'a');
        hyper_threshold_1(q)=optionalParameter(fit,'A1');
        hyper_threshold_2(q)=optionalParameter(fit,'A2');
        if isfinite(c(q)) && c(q)>0, K(q)=r(q)/c(q);
        elseif isfinite(c(q)), K(q)=Inf; end
        mean_component_nll(q)=details.mean_component_nll;
        variance_component_nll(q)=details.variance_component_nll;
        mean_standardized_rmse(q)=details.mean_standardized_rmse;
        variance_standardized_rmse(q)=details.variance_standardized_rmse;
        converged(q)=fit.converged; bound_hit(q)=fit.bound_hits.any;
        bound_parameters(q)=boundHitString(fit);
        prediction_valid(q)=details.prediction_details.all_valid;
        reported_fit_reliable(q)=fit.converged && prediction_valid(q) && ...
            strlength(string(details.failure_reason))==0;
        biological_region(q)=biologicalRegion(model,fit);
        cooperation_present(q)=hasCooperation(model,fit);
        parameters(q)=parameterString(fit.parameter_names,fit.parameters);
        profile=profiles(q);
        gamma_CI_low(q)=profile.ci_low;
        gamma_CI_high(q)=profile.ci_high;
        gamma_profile_component_low(q)=profile.component_low;
        gamma_profile_component_high(q)=profile.component_high;
        gamma_profile_reliable(q)=profile.reliable;
        gamma_profile_status(q)=profile.status;
        gamma_profile_at_lower_bound(q)=profile.at_lower_bound;
        gamma_profile_at_upper_bound(q)=profile.at_upper_bound;
    end
    delta_AIC=AIC-min(AIC); delta_AICc=AICc-min(AICc);
    delta_BIC=BIC-min(BIC); AIC_weight=informationWeights(AIC);
    AICc_weight=informationWeights(AICc); BIC_weight=informationWeights(BIC);
    weight_mean=ones(n,1); weight_variance=ones(n,1);
    summary=table(model_id,model_name,growth_type,allee_type, ...
        number_of_parameters,n_moment_rows,n_gaussian_components, ...
        weight_mean,weight_variance,logLik,AIC,AICc,BIC,delta_AIC, ...
        delta_AICc,delta_BIC,AIC_weight,AICc_weight,BIC_weight,gamma, ...
        gamma_CI_low,gamma_CI_high,gamma_profile_component_low, ...
        gamma_profile_component_high,gamma_profile_reliable, ...
        gamma_profile_status,gamma_profile_at_lower_bound, ...
        gamma_profile_at_upper_bound,tau,r,c,K,strong_threshold,weak_scale, ...
        hyper_threshold_1,hyper_threshold_2,mean_component_nll, ...
        variance_component_nll,mean_standardized_rmse, ...
        variance_standardized_rmse,converged,bound_hit,bound_parameters, ...
        prediction_valid,reported_fit_reliable,biological_region, ...
        cooperation_present,parameters);
    summary=sortrows(summary,'AICc'); summary.rank_AICc=(1:n).';
    summary=movevars(summary,'rank_AICc','Before','model_id');
end

function summary=summarizeWeighting(registry,weightingFits,options)
    rows=numel(options.variance_weights)*10;
    variance_weight=zeros(rows,1); weighting_scheme=strings(rows,1);
    model_id=strings(rows,1); AICc=nan(rows,1); BIC=nan(rows,1);
    gamma=nan(rows,1); c=nan(rows,1); strong_threshold=nan(rows,1);
    weak_scale=nan(rows,1); mean_standardized_rmse=nan(rows,1);
    variance_standardized_rmse=nan(rows,1); biological_region=strings(rows,1);
    reported_fit_reliable=false(rows,1); parameters=strings(rows,1);
    row=0;
    for w=1:numel(options.variance_weights)
        for q=1:10
            row=row+1; fit=weightingFits{w,q}; model=registry(q);
            variance_weight(row)=options.variance_weights(w);
            weighting_scheme(row)=sprintf('mean 1 : variance %g', ...
                options.variance_weights(w));
            model_id(row)=string(model.model_id); AICc(row)=fit.AICc;
            BIC(row)=fit.BIC; gamma(row)=parameterValue(fit,'gamma');
            c(row)=optionalParameter(fit,'c');
            strong_threshold(row)=optionalParameter(fit,'A');
            weak_scale(row)=optionalParameter(fit,'a');
            mean_standardized_rmse(row)= ...
                fit.likelihood_details.mean_standardized_rmse;
            variance_standardized_rmse(row)= ...
                fit.likelihood_details.variance_standardized_rmse;
            biological_region(row)=biologicalRegion(model,fit);
            reported_fit_reliable(row)=fit.converged && ...
                fit.likelihood_details.prediction_details.all_valid && ...
                strlength(string(fit.likelihood_details.failure_reason))==0;
            parameters(row)=parameterString(fit.parameter_names,fit.parameters);
        end
    end
    delta_AICc=nan(rows,1); delta_BIC=nan(rows,1); rank_AICc=nan(rows,1);
    AICc_weight=nan(rows,1); BIC_weight=nan(rows,1);
    for w=1:numel(options.variance_weights)
        mask=variance_weight==options.variance_weights(w);
        delta_AICc(mask)=AICc(mask)-min(AICc(mask));
        delta_BIC(mask)=BIC(mask)-min(BIC(mask));
        AICc_weight(mask)=informationWeights(AICc(mask));
        BIC_weight(mask)=informationWeights(BIC(mask));
        [~,order]=sort(AICc(mask)); indices=find(mask);
        rank_AICc(indices(order))=(1:10).';
    end
    summary=table(weighting_scheme,variance_weight,model_id,rank_AICc, ...
        AICc,delta_AICc,BIC,delta_BIC,AICc_weight,BIC_weight,gamma,c, ...
        strong_threshold,weak_scale,mean_standardized_rmse, ...
        variance_standardized_rmse,biological_region, ...
        reported_fit_reliable,parameters);
    summary=sortrows(summary,{'variance_weight','rank_AICc'});
end

function comparison=buildMethodComparison(momentSummary,transitionSummary)
    comparison=sortrows(momentSummary,'model_id');
    transition=sortrows(transitionSummary,'model_id');
    assert(all(comparison.model_id==transition.model_id));
    transition_rank_AICc=transition.rank_AICc;
    transition_delta_AICc=transition.delta_AICc;
    transition_delta_BIC=transition.delta_BIC;
    transition_gamma=transition.gamma;
    transition_c=transition.c;
    transition_strong_threshold=transition.strong_threshold;
    transition_weak_scale=transition.weak_scale;
    transition_biological_region_source=transition.biological_region;
    transition_biological_region=classifySummaryRegions(transition);
    transition_reported_fit_reliable=transition.reported_fit_reliable;
    rank_change_moment_minus_transition= ...
        comparison.rank_AICc-transition_rank_AICc;
    gamma_change_moment_minus_transition= ...
        comparison.gamma-transition_gamma;
    comparison=addvars(comparison,transition_rank_AICc, ...
        transition_delta_AICc,transition_delta_BIC,transition_gamma, ...
        transition_c,transition_strong_threshold,transition_weak_scale, ...
        transition_biological_region_source,transition_biological_region, ...
        transition_reported_fit_reliable, ...
        rank_change_moment_minus_transition, ...
        gamma_change_moment_minus_transition,'After','parameters');
end

% =========================================================================
% Moment-prediction validation
% =========================================================================

function validation=validateMomentPrediction(registry,fits,momentData,options)
    % Exact GBM check: the closure equations are exact for M01, gamma=1.
    model=registry(1); theta=model.default_initial_guess;
    theta(strcmp(model.parameter_names,'r'))=0.01;
    theta(strcmp(model.parameter_names,'tau'))=0.2;
    theta(strcmp(model.parameter_names,'gamma'))=1;
    exactOptions=struct('method','closure','closure_step_hours', ...
        options.closure_step_hours);
    exactPrediction=predictGroupedMoments(model,theta,momentData,exactOptions);
    observed=momentData.n_wells>0;
    t=momentData.time_hours(observed); x0=momentData.N0(observed);
    exactMean=x0.*exp(0.01*t);
    exactVariance=x0.^2.*exp(2*0.01*t).*(exp(0.2^2*t)-1);
    exactMeanError=max(abs(exactPrediction.predicted_mean(observed)-exactMean) ...
        ./max(abs(exactMean),1));
    exactVarianceError=max(abs( ...
        exactPrediction.predicted_variance(observed)-exactVariance) ...
        ./max(abs(exactVariance),1));
    exact=struct('model_id',"M01",'r',0.01,'tau',0.2,'gamma',1, ...
        'max_relative_mean_error',exactMeanError, ...
        'max_relative_variance_error',exactVarianceError, ...
        'passed',exactMeanError<1e-5 && exactVarianceError<1e-3, ...
        'mean_error_threshold',1e-5, ...
        'variance_error_threshold',1e-3);

    model_id=strings(10,1); step_mean_scaled_rmse=nan(10,1);
    step_variance_scaled_rmse=nan(10,1); mc_mean_scaled_rmse=nan(10,1);
    mc_variance_scaled_rmse=nan(10,1); mc_max_invalid_fraction=nan(10,1);
    step_refinement_pass=false(10,1); mc_agreement_flag=false(10,1);
    validation_status=strings(10,1);
    for q=1:10
        model=registry(q); fit=fits{q}; model_id(q)=string(model.model_id);
        coarseOptions=struct('method','closure','closure_step_hours', ...
            options.closure_step_hours);
        fineOptions=struct('method','closure','closure_step_hours', ...
            options.validation_step_hours);
        coarse=predictGroupedMoments(model,fit.parameters,momentData,coarseOptions);
        fine=predictGroupedMoments(model,fit.parameters,momentData,fineOptions);
        mask=momentData.likelihood_eligible & coarse.valid & fine.valid;
        [step_mean_scaled_rmse(q),step_variance_scaled_rmse(q)]= ...
            predictionDifference(coarse,fine,mask);
        step_refinement_pass(q)=step_mean_scaled_rmse(q)<0.01 && ...
            step_variance_scaled_rmse(q)<0.02;

        mcOptions=struct('method','monte_carlo','mc_paths',options.mc_paths, ...
            'mc_step_hours',options.mc_step_hours,'mc_seed',options.mc_seed, ...
            'boundary_treatment','absorb_zero');
        try
            [mc,mcDetails]=predictGroupedMoments( ...
                model,fit.parameters,momentData,mcOptions);
            mask=momentData.likelihood_eligible & coarse.valid & mc.valid;
            [mc_mean_scaled_rmse(q),mc_variance_scaled_rmse(q)]= ...
                predictionDifference(coarse,mc,mask);
            mc_max_invalid_fraction(q)=max( ...
                mcDetails.invalid_path_fraction_by_group);
        catch
            mc_mean_scaled_rmse(q)=Inf;
            mc_variance_scaled_rmse(q)=Inf;
            mc_max_invalid_fraction(q)=1;
        end
        mc_agreement_flag(q)=mc_mean_scaled_rmse(q)<0.10 && ...
            mc_variance_scaled_rmse(q)<0.25 && ...
            mc_max_invalid_fraction(q)<0.10;
        if step_refinement_pass(q) && mc_agreement_flag(q)
            validation_status(q)="step-refined and MC agreement within thresholds";
        elseif ~step_refinement_pass(q)
            validation_status(q)="RK4 step sensitivity; interpret fit cautiously";
        elseif mc_max_invalid_fraction(q)>=0.10
            validation_status(q)="Monte Carlo path failure/explosion warning";
        else
            validation_status(q)="closure-MC discrepancy; interpret fit cautiously";
        end
    end
    byModel=table(model_id,step_mean_scaled_rmse, ...
        step_variance_scaled_rmse,step_refinement_pass, ...
        mc_mean_scaled_rmse,mc_variance_scaled_rmse, ...
        mc_max_invalid_fraction,mc_agreement_flag,validation_status);
    validation=struct('exact_gbm',exact,'by_model',byModel, ...
        'production_closure_step_hours',options.closure_step_hours, ...
        'refined_closure_step_hours',options.validation_step_hours, ...
        'mc_paths',options.mc_paths,'mc_step_hours',options.mc_step_hours, ...
        'mc_seed',options.mc_seed, ...
        'mc_common_random_numbers',true, ...
        'mc_boundary_treatment','absorb_zero', ...
        'agreement_thresholds',struct('mean_scaled_rmse',0.10, ...
        'variance_scaled_rmse',0.25,'invalid_path_fraction',0.10));
end

function [meanError,varianceError]=predictionDifference(a,b,mask)
    if nnz(mask)==0
        meanError=Inf; varianceError=Inf; return
    end
    meanScale=max(abs(b.predicted_mean(mask)),1);
    varianceScale=max(abs(b.predicted_variance(mask)),1);
    meanError=sqrt(mean(((a.predicted_mean(mask)- ...
        b.predicted_mean(mask))./meanScale).^2));
    varianceError=sqrt(mean(((a.predicted_variance(mask)- ...
        b.predicted_variance(mask))./varianceScale).^2));
end

function conclusion=buildConclusion(primary,weighting,validation,comparison,options)
    best=sortrows(primary,'AICc'); best=best(1,:);
    transitionBest=sortrows(comparison,'transition_rank_AICc');
    transitionBest=transitionBest(1,:);
    winnerByWeight=strings(numel(options.variance_weights),1);
    gammaByWeight=nan(numel(options.variance_weights),1);
    regionByWeight=strings(numel(options.variance_weights),1);
    for w=1:numel(options.variance_weights)
        rows=weighting(weighting.variance_weight==options.variance_weights(w),:);
        rows=sortrows(rows,'rank_AICc');
        winnerByWeight(w)=rows.model_id(1);
        gammaByWeight(w)=rows.gamma(1);
        regionByWeight(w)=rows.biological_region(1);
    end
    supported=primary.delta_AICc<=options.support_delta_AICc & ...
        primary.reported_fit_reliable;
    conclusion=struct();
    conclusion.benchmark_label="Johnson-style methodology benchmark";
    conclusion.exact_replication=false;
    conclusion.primary_best_model=best.model_id;
    conclusion.primary_best_gamma=best.gamma;
    conclusion.primary_best_gamma_formal_CI=[best.gamma_CI_low, ...
        best.gamma_CI_high];
    conclusion.primary_best_gamma_profile_reliable= ...
        best.gamma_profile_reliable;
    conclusion.primary_best_region=best.biological_region;
    conclusion.transition_best_model=transitionBest.model_id;
    conclusion.selected_model_changed= ...
        best.model_id~=transitionBest.model_id;
    conclusion.gamma_change_from_transition= ...
        best.gamma-transitionBest.transition_gamma;
    conclusion.supported_cooperation=any( ...
        supported & primary.cooperation_present);
    conclusion.variance_weights=options.variance_weights;
    conclusion.winner_by_weight=winnerByWeight;
    conclusion.winner_gamma_by_weight=gammaByWeight;
    conclusion.winner_region_by_weight=regionByWeight;
    conclusion.weighting_changes_winner=numel(unique(winnerByWeight))>1;
    bestValidation=validation.by_model( ...
        validation.by_model.model_id==best.model_id,:);
    conclusion.best_model_step_refinement_pass= ...
        bestValidation.step_refinement_pass;
    conclusion.best_model_mc_agreement=bestValidation.mc_agreement_flag;
end

% =========================================================================
% Figures, artifact validation, and display
% =========================================================================

function files=makeFigures(primary,weighting,validation,comparison, ...
        momentData,primaryFits,profiles,folder)
    files=strings(0,1);
    ranked=sortrows(primary,'AICc');

    % Observed grouped moments and the best model's fitted moments.
    bestID=ranked.model_id(1);
    fitIDs=string(cellfun(@(fit) fit.model_id,primaryFits, ...
        'UniformOutput',false));
    fitIndex=find(fitIDs==bestID,1);
    bestFit=primaryFits{fitIndex};
    prediction=bestFit.likelihood_details.prediction;
    f=figure('Visible','off','Color','w','Position',[60 50 1320 760]);
    layout=tiledlayout(2,3,'Padding','compact','TileSpacing','compact');
    initialConditions=[2 4 10];
    for j=1:3
        mask=momentData.N0==initialConditions(j) & momentData.n_wells>0;
        nexttile(j); hold on;
        errorbar(momentData.time_hours(mask),momentData.observed_mean(mask), ...
            sqrt(momentData.sampling_variance_mean(mask)),'.', ...
            'Color',[0.18 0.42 0.72],'CapSize',2,'DisplayName','Observed');
        plot(momentData.time_hours(mask),prediction.predicted_mean(mask), ...
            '-','Color',[0.84 0.24 0.16],'LineWidth',1.7, ...
            'DisplayName',bestID+' prediction');
        title(sprintf('N_0 = %d: mean',initialConditions(j)));
        xlabel('Time (h)'); ylabel('Cell count'); grid on;
        if j==1, legend('Location','northwest'); end
        nexttile(j+3); hold on;
        errorbar(momentData.time_hours(mask),momentData.observed_variance(mask), ...
            sqrt(momentData.sampling_variance_variance(mask)),'.', ...
            'Color',[0.18 0.42 0.72],'CapSize',2,'DisplayName','Observed');
        plot(momentData.time_hours(mask),prediction.predicted_variance(mask), ...
            '-','Color',[0.84 0.24 0.16],'LineWidth',1.7, ...
            'DisplayName',bestID+' prediction');
        title(sprintf('N_0 = %d: variance',initialConditions(j)));
        xlabel('Time (h)'); ylabel('Cell-count variance'); grid on;
    end
    title(layout,sprintf(['Johnson-style grouped moments: best equal-weight ', ...
        'model %s'],bestID));
    files=saveFigurePair(f,folder,'johnson_moment_fit_best',files);

    % Information-criterion ranking under the prespecified equal weighting.
    f=figure('Visible','off','Color','w','Position',[100 100 1100 620]);
    tiledlayout(2,1,'Padding','compact','TileSpacing','compact');
    ids=categorical(ranked.model_id,ranked.model_id);
    nexttile;
    bar(ids,ranked.delta_AICc,'FaceColor',[0.20 0.48 0.75]);
    ylabel('\Delta AICc'); title('Equal-weight grouped-moment ranking'); grid on;
    nexttile;
    bar(ids,ranked.delta_BIC,'FaceColor',[0.28 0.62 0.42]);
    ylabel('\Delta BIC'); xlabel('Model (AICc order)'); grid on;
    files=saveFigurePair(f,folder,'johnson_moment_information_criteria',files);

    % Formal grouped-composite-likelihood profiles for gamma.
    ordered=compose("M%02d",(1:10).');
    f=figure('Visible','off','Color','w','Position',[50 50 1350 760]);
    layout=tiledlayout(2,5,'Padding','compact','TileSpacing','compact');
    for q=1:10
        profile=profiles(strcmp(string({profiles.model_id}),ordered(q)));
        nexttile; hold on;
        finite=isfinite(profile.likelihood_ratio) & ...
            profile.likelihood_ratio<25;
        plot(profile.grid(finite),profile.likelihood_ratio(finite),'-o', ...
            'LineWidth',1.15,'MarkerSize',3,'Color',[0.12 0.39 0.72]);
        yline(profile.critical_LR,'--','95%','Color',[0.78 0.20 0.18]);
        xline(profile.gamma_hat,':','Color',[0.15 0.15 0.15]);
        xlim([0.5 1]); ylim([0 8]); grid on;
        title(sprintf('%s: %.3f',ordered(q),profile.gamma_hat));
        if q>5, xlabel('\gamma'); end
        if q==1 || q==6, ylabel('Profile LR'); end
    end
    title(layout,['Formal grouped-composite-likelihood profiles; ', ...
        'whole-well calibration deferred to Part 5']);
    files=saveFigurePair(f,folder,'johnson_moment_gamma_profiles',files);

    % Sensitivity to the relative influence of mean and variance summaries.
    weightValues=unique(weighting.variance_weight,'stable');
    ordered=compose("M%02d",(1:10).');
    rankMatrix=nan(10,numel(weightValues));
    gammaMatrix=nan(10,numel(weightValues));
    winnerIDs=strings(numel(weightValues),1);
    winnerGamma=nan(numel(weightValues),1);
    for w=1:numel(weightValues)
        rows=weighting(weighting.variance_weight==weightValues(w),:);
        rows=sortrows(rows,'model_id');
        rankMatrix(:,w)=rows.rank_AICc;
        gammaMatrix(:,w)=rows.gamma;
        win=sortrows(rows,'rank_AICc');
        winnerIDs(w)=win.model_id(1); winnerGamma(w)=win.gamma(1);
    end
    f=figure('Visible','off','Color','w','Position',[80 80 1180 500]);
    layout=tiledlayout(1,2,'Padding','compact','TileSpacing','compact');
    nexttile;
    imagesc(weightValues,1:10,rankMatrix); colorbar;
    colormap(gca,flipud(parula(10))); clim([1 10]);
    yticks(1:10); yticklabels(ordered); xlabel('Variance-component weight');
    ylabel('Model'); title('AICc rank (1 is best)');
    for w=1:numel(weightValues)
        for q=1:10
            text(weightValues(w),q,sprintf('%d',rankMatrix(q,w)), ...
                'HorizontalAlignment','center','Color','k','FontSize',8);
        end
    end
    nexttile; hold on;
    plot(weightValues,winnerGamma,'-o','LineWidth',1.6, ...
        'MarkerFaceColor',[0.84 0.24 0.16]);
    for w=1:numel(weightValues)
        text(weightValues(w),winnerGamma(w)+0.028,winnerIDs(w), ...
            'HorizontalAlignment','center');
    end
    yline(0.5,'--','demographic','LabelHorizontalAlignment','left');
    yline(1,'--','environmental','LabelHorizontalAlignment','left');
    xlim([min(weightValues)-0.1,max(weightValues)+0.1]); ylim([0.48 1.02]);
    xlabel('Variance-component weight (mean weight = 1)');
    ylabel('Winning model \gamma'); title('Winner and noise exponent'); grid on;
    title(layout,'Prespecified grouped-likelihood weighting sensitivity');
    files=saveFigurePair(f,folder,'johnson_moment_weighting_sensitivity',files);

    % Numerical validation of the moment predictor.
    val=sortrows(validation.by_model,'model_id');
    f=figure('Visible','off','Color','w','Position',[90 90 1200 560]);
    layout=tiledlayout(1,2,'Padding','compact','TileSpacing','compact');
    nexttile;
    bar(categorical(val.model_id,val.model_id), ...
        [val.step_mean_scaled_rmse,val.step_variance_scaled_rmse]);
    yline(0.01,'--','mean threshold');
    yline(0.02,':','variance threshold');
    set(gca,'YScale','log'); ylabel('Scaled RMSE'); xlabel('Model');
    title('RK4 step: 4 h versus 2 h'); grid on;
    legend({'Mean','Variance'},'Location','northwest');
    nexttile;
    bar(categorical(val.model_id,val.model_id), ...
        [val.mc_mean_scaled_rmse,val.mc_variance_scaled_rmse]);
    yline(0.10,'--','mean threshold');
    yline(0.25,':','variance threshold');
    set(gca,'YScale','log'); ylabel('Scaled RMSE'); xlabel('Model');
    title(sprintf('Closure versus CRN Monte Carlo (%d paths)', ...
        validation.mc_paths)); grid on;
    legend({'Mean','Variance'},'Location','northwest');
    title(layout,'Moment-prediction validation');
    files=saveFigurePair(f,folder,'johnson_moment_prediction_validation',files);

    % B versus C: same wells and models, different likelihood target.
    byID=sortrows(comparison,'model_id');
    f=figure('Visible','off','Color','w','Position',[70 70 1320 470]);
    layout=tiledlayout(1,3,'Padding','compact','TileSpacing','compact');
    nexttile; hold on;
    scatter(byID.transition_rank_AICc,byID.rank_AICc,55,'filled');
    plot([1 10],[1 10],'k--');
    for q=1:height(byID)
        text(byID.transition_rank_AICc(q)+0.1,byID.rank_AICc(q), ...
            byID.model_id(q),'FontSize',8);
    end
    xlim([0.5 10.5]); ylim([0.5 10.5]);
    set(gca,'XDir','reverse','YDir','reverse');
    xlabel('Individual-transition rank'); ylabel('Grouped-moment rank');
    title('AICc rank'); grid on;
    nexttile; hold on; y=1:height(byID);
    hShift=plot(nan,nan,'-','Color',[0.55 0.55 0.55], ...
        'LineWidth',1.1);
    for q=1:height(byID)
        plot([byID.transition_gamma(q),byID.gamma(q)],[y(q),y(q)], ...
            '-','Color',[0.55 0.55 0.55],'LineWidth',1.1, ...
            'HandleVisibility','off');
    end
    hTransition=scatter(byID.transition_gamma,y,44, ...
        [0.10 0.42 0.75],'filled');
    hMoment=scatter(byID.gamma,y,44,[0.88 0.36 0.12],'filled');
    xline(0.5,'k--'); xline(1,'k--'); xlim([0.48 1.02]);
    yticks(y); yticklabels(byID.model_id); set(gca,'YDir','reverse');
    xlabel('\gamma'); ylabel('Model'); title('Noise-exponent shift'); grid on;
    legend([hShift,hTransition,hMoment], ...
        {'Model-wise shift','Individual transitions','Grouped moments'}, ...
        'Location','southeast');
    nexttile;
    values=[log10(1+byID.transition_delta_AICc), ...
        log10(1+byID.delta_AICc)];
    bar(categorical(byID.model_id,byID.model_id),values);
    ylabel('log_{10}(1+\Delta AICc)'); xlabel('Model');
    title('Within-method relative support'); grid on;
    legend({'Individual transitions','Grouped moments'},'Location','northwest');
    title(layout,['B versus C: same wells and candidates; different ', ...
        'likelihood targets (raw IC values are not compared)']);
    files=saveFigurePair(f,folder, ...
        'transition_vs_grouped_moment_comparison',files);
end

function files=saveFigurePair(f,folder,stem,files)
    png=fullfile(folder,[stem '.png']);
    pdf=fullfile(folder,[stem '.pdf']);
    exportgraphics(f,png,'Resolution',220);
    exportgraphics(f,pdf,'ContentType','vector');
    close(f); files=[files;string(png);string(pdf)];
end

function validateFinalArtifacts(matFile,csvFile,figureFiles,primary, ...
        weighting,validation,comparison,momentData,audit,primaryFits, ...
        weightingFits,profiles,options)
    assert(isfile(matFile) && isfile(csvFile));
    assert(height(primary)==10 && numel(unique(primary.model_id))==10);
    assert(all(sort(primary.model_id)==compose("M%02d",(1:10).')));
    assert(audit.n_wells==114 && audit.n_observed_rows==273);
    assert(audit.n_likelihood_rows==270 && ...
        audit.n_gaussian_components==540);
    assert(height(momentData)==282 && ...
        sum(momentData.n_zero_observations)>=75);
    assert(all(cellfun(@(f) ~isempty(f) && isfinite(f.nll),primaryFits)));
    assert(all(cellfun(@(f) ~isempty(f) && isfinite(f.nll),weightingFits(:))));
    assert(abs(sum(primary.AIC_weight)-1)<1e-10);
    assert(abs(sum(primary.AICc_weight)-1)<1e-10);
    assert(abs(sum(primary.BIC_weight)-1)<1e-10);
    assert(height(weighting)==10*numel(options.variance_weights));
    for w=options.variance_weights
        rows=weighting(weighting.variance_weight==w,:);
        assert(height(rows)==10 && abs(sum(rows.AICc_weight)-1)<1e-10);
        assert(abs(sum(rows.BIC_weight)-1)<1e-10);
    end
    assert(validation.exact_gbm.passed, ...
        'Exact GBM moment validation did not pass.');
    assert(height(validation.by_model)==10);
    assert(numel(profiles)==10 && all(arrayfun(@profileComplete,profiles)));
    assert(height(comparison)==10 && all(isfile(figureFiles)));
    assert(numel(figureFiles)==12);
    csv=readtable(csvFile,'TextType','string');
    assert(height(csv)==10);
    csv=sortrows(csv,'model_id'); expected=sortrows(comparison,'model_id');
    assert(all(csv.model_id==expected.model_id));
    assert(all(ismember({'transition_rank_AICc','transition_delta_AICc', ...
        'transition_delta_BIC','transition_gamma', ...
        'rank_change_moment_minus_transition'}, ...
        csv.Properties.VariableNames)));
end

function displaySummary(primary,validation,comparison,conclusion)
    fprintf('\n=== Equal-weight Johnson-style grouped-moment AICc ranking ===\n');
    disp(primary(:,{'rank_AICc','model_id','AICc','delta_AICc', ...
        'delta_BIC','gamma','gamma_CI_low','gamma_CI_high', ...
        'gamma_profile_reliable','mean_standardized_rmse', ...
        'variance_standardized_rmse','reported_fit_reliable', ...
        'biological_region'}));
    fprintf('\n=== Relative-weight sensitivity winners ===\n');
    for w=1:numel(conclusion.variance_weights)
        fprintf('Mean 1 : variance %g -> %s, gamma %.6f, %s\n', ...
            conclusion.variance_weights(w),conclusion.winner_by_weight(w), ...
            conclusion.winner_gamma_by_weight(w), ...
            conclusion.winner_region_by_weight(w));
    end
    fprintf('\n=== Preliminary B-versus-C comparison ===\n');
    disp(comparison(:,{'model_id','transition_rank_AICc','rank_AICc', ...
        'transition_delta_AICc','delta_AICc','transition_gamma','gamma', ...
        'transition_biological_region','biological_region'}));
    fprintf('\n=== Moment-prediction validation ===\n');
    fprintf('Exact GBM: max relative mean %.3g, variance %.3g, passed=%d.\n', ...
        validation.exact_gbm.max_relative_mean_error, ...
        validation.exact_gbm.max_relative_variance_error, ...
        validation.exact_gbm.passed);
    disp(validation.by_model);
    fprintf(['\nGrouped best: %s (gamma %.6f, %s); transition best: %s; ', ...
        'winner changed=%d.\n'],conclusion.primary_best_model, ...
        conclusion.primary_best_gamma,conclusion.primary_best_region, ...
        conclusion.transition_best_model,conclusion.selected_model_changed);
    fprintf('Weighting changes winner=%d. Part-5 bootstrap remains pending.\n', ...
        conclusion.weighting_changes_winner);
end

function results=assembleResults(saved,matFile,csvFile,figureFiles)
    results=saved;
    results.mat_file=matFile; results.csv_file=csvFile;
    results.figure_files=figureFiles;
end

% =========================================================================
% Small utilities
% =========================================================================

function fit=findTransitionFit(transition,id)
    index=find(string(transition.modelIDs(:))==id,1);
    assert(~isempty(index) && ~isempty(transition.fits{index}), ...
        'Completed Part 3 does not contain %s.',id);
    fit=transition.fits{index};
end

function value=parameterValue(fit,name)
    index=find(strcmp(fit.parameter_names,name),1);
    assert(~isempty(index),'Parameter %s not found.',name);
    value=fit.parameters(index);
end

function value=optionalParameter(fit,name)
    index=find(strcmp(fit.parameter_names,name),1);
    if isempty(index), value=NaN; else, value=fit.parameters(index); end
end

function tf=hasCooperation(model,fit)
    switch model.allee_type
        case 'weak'
            index=find(strcmp(model.parameter_names,'a'),1);
            tf=parameterValue(fit,'a')>model.lower_bounds(index)+1e-4;
        case 'strong'
            tf=parameterValue(fit,'A')>1e-6;
        case 'strong_weak'
            A=parameterValue(fit,'A');
            a=parameterValue(fit,'a');
            tf=A>1e-6 || A+a>1e-6;
        otherwise
            tf=false;
    end
end

function region=biologicalRegion(model,fit)
    switch model.allee_type
        case 'none'
            region="no Allee factor";
        case 'weak'
            index=find(strcmp(model.parameter_names,'a'),1);
            if parameterValue(fit,'a')<=model.lower_bounds(index)+1e-4
                region="weak factor collapsed to no-Allee limit";
            else
                region="weak Allee slowing";
            end
        case 'strong'
            if parameterValue(fit,'A')<=1e-6
                region="threshold collapsed to zero";
            else
                region="positive strong threshold";
            end
        case 'strong_weak'
            A=parameterValue(fit,'A');
            a=parameterValue(fit,'a');
            region=classifyRegionFromValues('strong_weak',A,a);
        case 'hyper'
            region="exploratory two-threshold factor";
    end
end

function regions=classifySummaryRegions(summary)
    regions=strings(height(summary),1);
    for q=1:height(summary)
        regions(q)=classifyRegionFromValues(summary.allee_type(q), ...
            summary.strong_threshold(q),summary.weak_scale(q));
    end
end

function region=classifyRegionFromValues(alleeType,A,a)
    switch char(alleeType)
        case 'none'
            region="no Allee factor";
        case 'weak'
            if ~isfinite(a) || a<=1e-4
                region="weak factor collapsed to no-Allee limit";
            else
                region="weak Allee slowing";
            end
        case 'strong'
            if ~isfinite(A) || A<=1e-6
                region="threshold collapsed to zero";
            else
                region="positive strong threshold";
            end
        case 'strong_weak'
            % h=(x-A)/(x+a), so h'=(a+A)/(x+a)^2. A<0 is still a
            % threshold-free weak Allee region whenever -a<A<0.
            if A>1e-6
                region="positive strong threshold";
            elseif A+a>1e-6
                region="threshold-free weak Allee slowing";
            elseif abs(A+a)<=1e-6
                region="no-Allee limit (A=-a)";
            else
                region="inverse low-density effect (A<-a)";
            end
        case 'hyper'
            region="exploratory two-threshold factor";
        otherwise
            region="unclassified";
    end
end

function text=boundHitString(fit)
    hit=fit.bound_hits.lower | fit.bound_hits.upper;
    if any(hit)
        text=string(strjoin(fit.parameter_names(hit),','));
    else
        text="none";
    end
end

function weights=informationWeights(criterion)
    finite=isfinite(criterion); weights=zeros(size(criterion));
    delta=criterion(finite)-min(criterion(finite));
    raw=exp(-0.5.*delta); weights(finite)=raw./sum(raw);
end

function text=parameterString(names,theta)
    pieces=cell(1,numel(theta));
    for q=1:numel(theta)
        pieces{q}=sprintf('%s=%.8g',names{q},theta(q));
    end
    text=string(strjoin(pieces,', '));
end

function [A,b]=hyperConstraint(model,gap)
    A=zeros(0,numel(model.parameter_names)); b=zeros(0,1);
    if strcmp(model.allee_type,'hyper')
        i=find(strcmp(model.parameter_names,'A1'),1);
        j=find(strcmp(model.parameter_names,'A2'),1);
        A=zeros(1,numel(model.parameter_names));
        A(i)=1; A(j)=-1; b=-gap;
    end
end

function pairs=hyperPairs(model)
    pairs=zeros(0,2);
    if strcmp(model.allee_type,'hyper')
        pairs=[find(strcmp(model.parameter_names,'A1'),1), ...
            find(strcmp(model.parameter_names,'A2'),1)];
    end
end

function pairs=adjustedHyperPairs(model,free)
    pairs=zeros(0,2); original=hyperPairs(model);
    if ~isempty(original)
        i=find(free==original(1),1); j=find(free==original(2),1);
        if ~isempty(i) && ~isempty(j), pairs=[i,j]; end
    end
end

function critical=chiSquareOneCritical(confidence)
    critical=2.*erfinv(confidence).^2;
end

function tf=profileComplete(profile)
    tf=strlength(string(profile.model_id))>0 && ...
        isfinite(profile.gamma_hat) && ~isempty(profile.grid) && ...
        numel(profile.grid)==numel(profile.nll);
end

function profile=emptyGammaProfile()
    profile=struct('model_id',"",'gamma_hat',NaN,'ci_low',NaN, ...
        'ci_high',NaN,'component_low',NaN,'component_high',NaN, ...
        'confidence',NaN,'critical_LR',NaN,'at_lower_bound',false, ...
        'at_upper_bound',false,'reliable',false,'status',"", ...
        'grid',[],'nll',[],'likelihood_ratio',[],'parameters',[], ...
        'exitflag',[],'connected_component',[],'best_nll',Inf, ...
        'best_parameters',[],'baseline_nll',Inf, ...
        'calibration_note',"");
end

function textValue=formatNumber(value)
    if isnan(value)
        textValue='unresolved';
    elseif isinf(value)
        textValue='Inf';
    else
        textValue=sprintf('%.6f',value);
    end
end

function value=conditionalString(condition,trueValue,falseValue)
    if condition, value=trueValue; else, value=falseValue; end
end
