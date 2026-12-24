function results = run_model_data_method_sensitivity(userOptions)
%RUN_MODEL_DATA_METHOD_SENSITIVITY Prompt 10, Part 5 synthesis/bootstrap.
%
% This driver verifies and synthesizes secondary Analyses A--C and performs
% a nonparametric bootstrap that resamples complete wells within N0. The
% same subset draw is used for Analyses B and C in each replicate, giving a
% paired likelihood-target comparison. Individual transitions are never
% resampled independently.
%
% No new project output file is authorized by Prompt 10 Part 5. The complete
% numerical result is returned in memory. A resumable computational
% checkpoint is stored in tempdir by default and is not a project deliverable.

    if nargin<1 || isempty(userOptions), userOptions=struct(); end
    options=defaults(userOptions);
    thisDir=fileparts(mfilename('fullpath'));
    phase2Root=fullfile(thisDir,'..','..');
    addpath(fullfile(phase2Root,'code','models'));
    addpath(fullfile(phase2Root,'code','likelihood'));
    addpath(fullfile(phase2Root,'code','analysis'));

    paths=projectPaths(phase2Root);
    artifactAudit=verifySecondaryArtifacts(paths);
    data=load(paths.processed,'raw','transitions','meta','diagnostics');
    analysisA=load(paths.analysisA);
    analysisB=load(paths.analysisB);
    analysisC=load(paths.analysisC);
    primary=load(paths.primaryLayer3);
    registry=getModelRegistry('layer3','c');
    modelIDs=string(options.model_ids(:));
    validateInputs(data,analysisA,analysisB,analysisC,registry,modelIDs);

    dateAudit=buildDateAudit(data.raw.traj,options);
    baseFits=collectBaseFits(analysisA,analysisB,analysisC,modelIDs);
    factorialSummary=buildFactorialSummary( ...
        primary,analysisA,analysisB,analysisC);

    fprintf('\n============================================================\n');
    fprintf('PROMPT 10 PART 5: factorial synthesis and whole-well bootstrap\n');
    fprintf('Models: %s\n',strjoin(modelIDs,', '));
    fprintf('Replicates: %d; strata: N0; date jointly stratified: %d\n', ...
        options.n_bootstrap,options.stratify_by_date);
    fprintf('A: full transitions; B: subset transitions; C: subset moments\n');
    fprintf('B and C share the same resampled wells in every replicate.\n');
    fprintf('============================================================\n');
    disp(factorialSummary);
    fprintf(['Date audit: %d joint N0/date cells; %d singletons; %d cells ', ...
        'with at most two wells.\n'],dateAudit.n_joint_strata, ...
        dateAudit.n_singleton_strata,dateAudit.n_strata_at_most_two);

    signature=checkpointSignature(options,modelIDs);
    [replicateResults,completed]=initializeCheckpoint( ...
        options.checkpoint_file,signature,options);
    pending=find(~completed);
    if ~isempty(pending)
        runBootstrapBlocks(pending);
    else
        fprintf('Reusing %d completed whole-well bootstrap replicates.\n', ...
            options.n_bootstrap);
    end

    modelBootstrapSummary=summarizeModels( ...
        replicateResults,modelIDs,options);
    alleeBootstrapSummary=summarizeAlleeContrast( ...
        replicateResults,modelIDs,options);
    effectBootstrapSummary=summarizeFactorialEffects( ...
        replicateResults,modelIDs,options);

    fprintf('\nComputing formal/Hessian versus bootstrap comparison ...\n');
    formalUncertaintySummary=buildFormalUncertaintySummary( ...
        data,analysisA,analysisB,analysisC,registry, ...
        modelBootstrapSummary,options);
    artifactAudit.final_checkpoint_complete=all(completed);
    artifactAudit.bootstrap_replicates=options.n_bootstrap;
    artifactAudit.bootstrap_models=modelIDs;
    artifactAudit.whole_well_resampling=true;
    artifactAudit.stratified_by_N0=true;
    artifactAudit.stratified_by_date=options.stratify_by_date;

    results=struct();
    results.factorial_summary=factorialSummary;
    results.model_bootstrap_summary=modelBootstrapSummary;
    results.allee_bootstrap_summary=alleeBootstrapSummary;
    results.effect_bootstrap_summary=effectBootstrapSummary;
    results.formal_uncertainty_summary=formalUncertaintySummary;
    results.date_stratification_audit=dateAudit;
    results.artifact_audit=artifactAudit;
    results.replicate_results=replicateResults;
    results.options=options;
    results.checkpoint_signature=signature;
    results.provenance=struct('created',datetime('now','TimeZone','local'), ...
        'driver',mfilename,'phase2_root',string(phase2Root), ...
        'analysis_A_file',string(paths.analysisA), ...
        'analysis_B_file',string(paths.analysisB), ...
        'analysis_C_file',string(paths.analysisC), ...
        'checkpoint_file',string(options.checkpoint_file), ...
        'checkpoint_is_project_deliverable',false, ...
        'matlab_release',version('-release'));
    saveCheckpoint(options.checkpoint_file,signature,replicateResults, ...
        completed,results,options);
    validateFinalResults(results,modelIDs,options);
    displayResults(results);

    function runBootstrapBlocks(indices)
        useParallel=prepareParallel(options);
        for startIndex=1:options.block_size:numel(indices)
            block=indices(startIndex:min(startIndex+options.block_size-1, ...
                numel(indices)));
            if useParallel
                pool=gcp('nocreate');
                futures=parfeval(pool,@bootstrapOneReplicate,1,data, ...
                    registry,baseFits,modelIDs,block(1),options);
                for j=2:numel(block)
                    futures(j)=parfeval(pool,@bootstrapOneReplicate,1, ...
                        data,registry,baseFits,modelIDs,block(j),options);
                end
                for j=1:numel(block)
                    [futureIndex,value]=fetchNext(futures);
                    replicateResults{block(futureIndex)}=value;
                    completed(block(futureIndex))=true;
                    saveCheckpoint(options.checkpoint_file,signature, ...
                        replicateResults,completed,[],options);
                    fprintf(['Bootstrap checkpoint: %d/%d replicates ', ...
                        'complete (replicate %d).\n'],nnz(completed), ...
                        options.n_bootstrap,block(futureIndex));
                end
            else
                blockResults=cell(numel(block),1);
                for j=1:numel(block)
                    blockResults{j}=bootstrapOneReplicate(data,registry, ...
                        baseFits,modelIDs,block(j),options);
                end
                for j=1:numel(block)
                    replicateResults{block(j)}=blockResults{j};
                    completed(block(j))=true;
                    saveCheckpoint(options.checkpoint_file,signature, ...
                        replicateResults,completed,[],options);
                    fprintf(['Bootstrap checkpoint: %d/%d replicates ', ...
                        'complete (replicate %d).\n'],nnz(completed), ...
                        options.n_bootstrap,block(j));
                end
            end
        end
    end
end

% =========================================================================
% Configuration and input verification
% =========================================================================

function options=defaults(user)
    options=struct( ...
        'n_bootstrap',100, ...
        'seed',20260805, ...
        'model_ids',{{'M01','M02','M05','M09'}}, ...
        'confidence',0.95, ...
        'stratify_by_date',false, ...
        'block_size',4, ...
        'use_parallel',true, ...
        'parallel_workers',4, ...
        'resume_checkpoint',true, ...
        'transition_max_iterations',120, ...
        'transition_max_evaluations',1200, ...
        'grouped_max_iterations',120, ...
        'grouped_max_evaluations',1200, ...
        'retry_max_iterations',240, ...
        'retry_max_evaluations',2400, ...
        'ait_order',2, ...
        'zero_policy','exclude', ...
        'state_floor',0.5, ...
        'max_trim_fraction',0.01, ...
        'max_standardized_drift',1, ...
        'ordering_gap',1e-8, ...
        'penalty',1e100, ...
        'checkpoint_file',fullfile(tempdir, ...
            'Project1_Prompt10_Part5_bootstrap_checkpoint.mat'));
    names=fieldnames(user);
    for q=1:numel(names), options.(names{q})=user.(names{q}); end
    validateattributes(options.n_bootstrap,{'numeric'}, ...
        {'scalar','integer','positive'});
    validateattributes(options.block_size,{'numeric'}, ...
        {'scalar','integer','positive'});
    options.model_ids=cellstr(string(options.model_ids(:)));
end

function paths=projectPaths(root)
    paths=struct();
    paths.processed=fullfile(root,'data','processed','bt474_clean.mat');
    paths.primaryLayer3=fullfile(root,'outputs','layer3_gamma_summary.mat');
    paths.analysisA=fullfile(root,'outputs', ...
        'fullgrid_full_transition_summary.mat');
    paths.analysisB=fullfile(root,'outputs', ...
        'fullgrid_johnson_subset_transition_summary.mat');
    paths.analysisC=fullfile(root,'outputs', ...
        'fullgrid_johnson_subset_moment_summary.mat');
    paths.csvA=replace(paths.analysisA,'.mat','.csv');
    paths.csvB=replace(paths.analysisB,'.mat','.csv');
    paths.csvC=replace(paths.analysisC,'.mat','.csv');
    paths.figureA=fullfile(root,'figures','uncertainty','fullgrid_full');
    paths.figureB=fullfile(root,'figures','uncertainty', ...
        'johnson_subset_transition');
    paths.figureC=fullfile(root,'figures','uncertainty', ...
        'johnson_subset_moments');
end

function audit=verifySecondaryArtifacts(paths)
    required={paths.analysisA,paths.csvA,paths.analysisB,paths.csvB, ...
        paths.analysisC,paths.csvC};
    assert(all(isfile(required)),'Part 5 requires all three output pairs.');
    assert(all(isfolder({paths.figureA,paths.figureB,paths.figureC})));
    A=load(paths.analysisA,'analysisStatus','summary');
    B=load(paths.analysisB,'analysisStatus','subsetSummary','subsetAudit');
    C=load(paths.analysisC,'analysisStatus','primarySummary','momentAudit', ...
        'validationSummary','gammaProfiles');
    assert(A.analysisStatus.complete && B.analysisStatus.complete && ...
        C.analysisStatus.complete);
    assert(height(A.summary)==10 && height(B.subsetSummary)==10 && ...
        height(C.primarySummary)==10);
    assert(sum(B.subsetAudit.n_wells)==114 && ...
        sum(B.subsetAudit.n_transitions_total)==9890 && ...
        sum(B.subsetAudit.n_positive_endpoints)==9858);
    assert(C.momentAudit.n_wells==114 && ...
        C.momentAudit.n_likelihood_rows==270 && ...
        C.momentAudit.n_gaussian_components==540);
    counts=[countFigurePairs(paths.figureA), ...
        countFigurePairs(paths.figureB),countFigurePairs(paths.figureC)];
    assert(isequal(counts,[3 4 6]));
    audit=struct('output_pairs_verified',true, ...
        'analysis_A_rows',height(A.summary), ...
        'analysis_B_rows',height(B.subsetSummary), ...
        'analysis_C_rows',height(C.primarySummary), ...
        'subset_wells',sum(B.subsetAudit.n_wells), ...
        'subset_transitions_total',sum(B.subsetAudit.n_transitions_total), ...
        'subset_transitions_positive',sum(B.subsetAudit.n_positive_endpoints), ...
        'moment_rows',C.momentAudit.n_likelihood_rows, ...
        'moment_components',C.momentAudit.n_gaussian_components, ...
        'figure_pairs_A_B_C',counts, ...
        'all_figure_pairs_verified',true);
end

function count=countFigurePairs(folder)
    png=dir(fullfile(folder,'*.png')); pdf=dir(fullfile(folder,'*.pdf'));
    pngStems=erase(string({png.name}),'.png');
    pdfStems=erase(string({pdf.name}),'.pdf');
    assert(isequal(sort(pngStems),sort(pdfStems)));
    count=numel(pngStems);
end

function validateInputs(data,A,B,C,registry,modelIDs)
    assert(data.raw.n_selected==357 && ...
        isequal(double(data.raw.N0_list(:).'),1:18));
    assert(numel(unique(data.transitions.trajectory_id))==357);
    assert(A.analysisStatus.complete && B.analysisStatus.complete && ...
        C.analysisStatus.complete);
    registryIDs=string({registry.model_id});
    assert(all(ismember(modelIDs,registryIDs)));
    assert(all(ismember(["M01","M02"],modelIDs)), ...
        'No-Allee reference models M01 and M02 are required.');
    assert(all(ismember(["M05","M09"],modelIDs)), ...
        'Selected/competitive Allee models M05 and M09 are required.');
end

function audit=buildDateAudit(trajectories,options)
    n0=double([trajectories.N0]).';
    dates=string({trajectories.date}).';
    [group,stratumN0,stratumDate]=findgroups(n0,dates);
    counts=splitapply(@numel,n0,group);
    audit=struct();
    audit.n_dates=numel(unique(dates));
    audit.n_joint_strata=numel(counts);
    audit.n_singleton_strata=nnz(counts==1);
    audit.n_strata_at_most_two=nnz(counts<=2);
    audit.joint_strata=table(stratumN0,stratumDate,counts, ...
        'VariableNames',{'N0','experiment_date','n_wells'});
    audit.primary_stratification="N0";
    audit.date_stratification_used=options.stratify_by_date;
    if options.stratify_by_date
        audit.decision_reason="explicitly requested despite sparse joint cells";
    else
        audit.decision_reason= ...
            "date is strongly confounded with N0; 9 joint cells are "+ ...
            "singletons and 14 contain at most two wells";
    end
end

function fits=collectBaseFits(A,B,C,modelIDs)
    fits=cell(3,numel(modelIDs));
    for q=1:numel(modelIDs)
        id=modelIDs(q);
        index=find(string(A.modelIDs(:))==id,1); fits{1,q}=A.fits{index};
        index=find(string(B.modelIDs(:))==id,1); fits{2,q}=B.fits{index};
        index=find(string(C.modelIDs(:))==id,1); fits{3,q}=C.primaryFits{index};
    end
end

% =========================================================================
% Factorial point-estimate synthesis
% =========================================================================

function summary=buildFactorialSummary(primary,A,B,C)
    primaryBest=sortrows(primary.gammaSummary,'rank_free_AICc');
    aBest=sortrows(A.summary,'rank_AICc');
    bBest=sortrows(B.subsetSummary,'rank_AICc');
    cBest=sortrows(C.primarySummary,'rank_AICc');
    comparison=["Primary Prompt 9 versus A";"A versus B";"B versus C"];
    factor_changed=["retained drift grid";"initial-condition coverage"; ...
        "likelihood target"];
    source_analysis=["Primary Prompt 9";"A: full transitions"; ...
        "B: subset transitions"];
    target_analysis=["A: full-grid transitions";"B: subset transitions"; ...
        "C: subset grouped moments"];
    source_model=[primaryBest.model_id(1);aBest.model_id(1);bBest.model_id(1)];
    target_model=[aBest.model_id(1);bBest.model_id(1);cBest.model_id(1)];
    source_gamma=[primaryBest.gamma_hat(1);aBest.gamma(1);bBest.gamma(1)];
    target_gamma=[aBest.gamma(1);bBest.gamma(1);cBest.gamma(1)];
    gamma_shift=target_gamma-source_gamma;
    source_region=[normalizeRegionLabel(primaryBest.biological_region(1)); ...
        correctRegion(aBest(1,:));correctRegion(bBest(1,:))];
    target_region=[correctRegion(aBest(1,:));correctRegion(bBest(1,:)); ...
        correctRegion(cBest(1,:))];
    selected_drift_changed=source_model~=target_model;
    biological_region_changed=source_region~=target_region;
    source_reliable=[primaryBest.free_fit_reliable(1); ...
        aBest.reported_fit_reliable(1);bBest.reported_fit_reliable(1)];
    target_reliable=[aBest.reported_fit_reliable(1); ...
        bBest.reported_fit_reliable(1);cBest.reported_fit_reliable(1)];
    summary=table(comparison,factor_changed,source_analysis,target_analysis, ...
        source_model,target_model,selected_drift_changed,source_gamma, ...
        target_gamma,gamma_shift,source_region,target_region, ...
        biological_region_changed,source_reliable,target_reliable);
end

function region=normalizeRegionLabel(value)
    value=string(value);
    if contains(value,"negative-A") || contains(value,"inverse")
        region="inverse low-density effect";
    else
        region=value;
    end
end

function region=correctRegion(row)
    type=string(row.allee_type);
    if type=="strong_weak"
        A=row.strong_threshold; a=row.weak_scale;
        if A>1e-6
            region="positive strong threshold";
        elseif A+a>1e-6
            region="threshold-free weak Allee slowing";
        elseif abs(A+a)<=1e-6
            region="no-Allee limit";
        else
            region="inverse low-density effect";
        end
    elseif type=="weak"
        if row.weak_scale>1e-4, region="weak Allee slowing";
        else, region="weak factor collapsed to no-Allee"; end
    elseif type=="none"
        region="no Allee factor";
    elseif type=="strong"
        if row.strong_threshold>1e-6, region="positive strong threshold";
        else, region="threshold collapsed to zero"; end
    else
        region="exploratory two-threshold factor";
    end
end

% =========================================================================
% Checkpoint and parallel orchestration
% =========================================================================

function signature=checkpointSignature(options,modelIDs)
    signature=struct('version',1,'n_bootstrap',options.n_bootstrap, ...
        'seed',options.seed,'model_ids',modelIDs, ...
        'stratify_by_date',options.stratify_by_date, ...
        'ait_order',options.ait_order, ...
        'transition_max_iterations',options.transition_max_iterations, ...
        'grouped_max_iterations',options.grouped_max_iterations);
end

function [replicates,completed]=initializeCheckpoint(file,signature,options)
    replicates=cell(options.n_bootstrap,1);
    completed=false(options.n_bootstrap,1);
    if options.resume_checkpoint && isfile(file)
        saved=load(file,'signature','replicateResults','completed');
        if isfield(saved,'signature') && isequaln(saved.signature,signature)
            replicates=saved.replicateResults;
            completed=saved.completed;
            fprintf('Resuming temporary Part-5 checkpoint: %d/%d complete.\n', ...
                nnz(completed),options.n_bootstrap);
        end
    end
end

function saveCheckpoint(file,signature,replicateResults,completed,results,options)
    checkpointCreated=datetime('now','TimeZone','local');
    if isempty(results)
        save(file,'signature','replicateResults','completed','options', ...
            'checkpointCreated','-v7.3');
    else
        save(file,'signature','replicateResults','completed','options', ...
            'checkpointCreated','results','-v7.3');
    end
end

function useParallel=prepareParallel(options)
    useParallel=false;
    if ~options.use_parallel || ...
            ~license('test','Distrib_Computing_Toolbox')
        return
    end
    try
        pool=gcp('nocreate');
        if isempty(pool)
            pool=parpool('local',options.parallel_workers);
        end
        useParallel=pool.NumWorkers>1;
        fprintf('Bootstrap parallel pool: %d workers.\n',pool.NumWorkers);
    catch ME
        warning('Part5:parallelFallback', ...
            'Parallel pool unavailable (%s); using serial execution.',ME.message);
        useParallel=false;
    end
end

% =========================================================================
% One complete bootstrap replicate
% =========================================================================

function result=bootstrapOneReplicate(data,registry,baseFits,modelIDs,b,options)
    seedA=options.seed+1000*b+11;
    seedSubset=options.seed+1000*b+29;
    [bootA,auditA]=bootstrapWellsStratified(data,struct( ...
        'initial_conditions',1:18,'seed',seedA, ...
        'stratify_by_date',options.stratify_by_date,'replicate_id',b));
    [bootSubset,auditSubset]=bootstrapWellsStratified(data,struct( ...
        'initial_conditions',[2 4 10],'seed',seedSubset, ...
        'stratify_by_date',options.stratify_by_date,'replicate_id',b));
    [momentData,momentAudit]=buildGroupedMomentData(bootSubset);

    nModels=numel(modelIDs); fits=cell(3,nModels);
    for q=1:nModels
        index=find(strcmp({registry.model_id},char(modelIDs(q))),1);
        model=registry(index);
        fits{1,q}=fitTransitionBootstrap(model,bootA.transitions, ...
            baseFits{1,q},options,seedA+q);
        fits{2,q}=fitTransitionBootstrap(model,bootSubset.transitions, ...
            baseFits{2,q},options,seedSubset+q);
        fits{3,q}=fitGroupedBootstrap(model,momentData, ...
            baseFits{3,q},options,seedSubset+100+q);
    end
    result=struct('replicate',b,'seed_A',seedA,'seed_subset',seedSubset, ...
        'analysis_names',["A_full_transition","B_subset_transition", ...
        "C_subset_grouped_moments"], ...
        'model_ids',modelIDs,'fits',{fits}, ...
        'audit_A',compactAudit(auditA), ...
        'audit_subset',compactAudit(auditSubset), ...
        'moment_audit',compactMomentAudit(momentAudit), ...
        'B_C_share_identical_well_draw',true);
end

function audit=compactAudit(source)
    audit=rmfield(source,'draw_map');
end

function audit=compactMomentAudit(source)
    audit=struct('n_wells',source.n_wells,'n_rows',source.n_rows, ...
        'n_observed_rows',source.n_observed_rows, ...
        'n_likelihood_rows',source.n_likelihood_rows, ...
        'n_gaussian_components',source.n_gaussian_components);
end

function record=fitTransitionBootstrap(model,transitions,baseFit,options,seed)
    fitOptions=transitionFitOptions(baseFit.parameters,options,seed, ...
        options.transition_max_iterations,options.transition_max_evaluations);
    try
        fit=fitOneModel(model,transitions,fitOptions);
    catch ME
        fit=[]; firstFailure=string(ME.message);
    end
    if isempty(fit) || ~isfinite(fit.nll) || fit.nll>=options.penalty || ...
            ~fit.converged
        if ~isempty(fit) && isfinite(fit.nll)
            retryCenter=fit.parameters;
        else
            retryCenter=baseFit.parameters;
        end
        starts=retryStarts(model,retryCenter);
        fitOptions=transitionFitOptions(starts,options,seed+500, ...
            options.retry_max_iterations,options.retry_max_evaluations);
        try
            fit=fitOneModel(model,transitions,fitOptions);
            firstFailure="retried after initial failure";
        catch ME
            record=failedRecord(model,"transition",ME.message); return
        end
    elseif ~exist('firstFailure','var')
        firstFailure="";
    end
    record=compactFit(fit,model,"transition",firstFailure);
end

function fitOptions=transitionFitOptions(starts,options,seed,maxIter,maxEval)
    if isvector(starts), starts=starts(:).'; end
    fitOptions=struct('likelihood','aitsahalia','ait_order',options.ait_order, ...
        'n_starts',size(starts,1),'start_points',starts,'seed',seed, ...
        'use_fmincon',true,'fallback_on_error',true,'display','off', ...
        'max_iterations',maxIter,'max_function_evaluations',maxEval, ...
        'optimality_tolerance',1e-6,'step_tolerance',1e-9, ...
        'function_tolerance',1e-7,'ordering_gap',options.ordering_gap, ...
        'penalty',options.penalty,'zero_policy',options.zero_policy, ...
        'state_floor',options.state_floor, ...
        'max_trim_fraction',options.max_trim_fraction, ...
        'max_standardized_drift',options.max_standardized_drift);
end

function record=fitGroupedBootstrap(model,momentData,baseFit,options,seed)
    theta0=baseFit.parameters(:).';
    [fit,ok,message]=runGroupedOptimizer(model,momentData,theta0,options, ...
        options.grouped_max_iterations,options.grouped_max_evaluations);
    if ~ok || ~fit.converged
        if ~isempty(fit) && isfinite(fit.nll)
            retryCenter=fit.parameters;
        else
            retryCenter=theta0;
        end
        starts=retryStarts(model,retryCenter);
        best=[]; bestNLL=Inf; retryMessage=message;
        for q=1:size(starts,1)
            [candidate,candidateOK,candidateMessage]=runGroupedOptimizer( ...
                model,momentData,starts(q,:),options, ...
                options.retry_max_iterations,options.retry_max_evaluations);
            if candidateOK && candidate.converged && candidate.nll<bestNLL
                best=candidate; bestNLL=candidate.nll;
            else
                retryMessage=retryMessage+" | "+candidateMessage;
            end
        end
        if isempty(best)
            record=failedRecord(model,"grouped moments",retryMessage); return
        end
        fit=best; message="retried after initial failure";
    end
    fit.seed=seed;
    record=compactFit(fit,model,"grouped moments",message);
end

function [fit,ok,message]=runGroupedOptimizer( ...
        model,momentData,theta0,options,maxIter,maxEval)
    lb=double(model.lower_bounds(:).'); ub=double(model.upper_bounds(:).');
    theta0=min(max(theta0,lb),ub);
    likelihoodOptions=struct('weight_mean',1,'weight_variance',1, ...
        'penalty',options.penalty,'prediction_options', ...
        struct('method','closure','closure_step_hours',4));
    objective=@(theta) safeGroupedObjective( ...
        theta,momentData,model,likelihoodOptions,options.penalty);
    [Aineq,bineq]=hyperConstraint(model,options.ordering_gap);
    message="";
    try
        solverOptions=optimoptions('fmincon','Algorithm','sqp','Display','off', ...
            'MaxIterations',maxIter,'MaxFunctionEvaluations',maxEval, ...
            'OptimalityTolerance',1e-6,'StepTolerance',1e-9, ...
            'FunctionTolerance',1e-7);
        [theta,~,exitflag,output]=fmincon(objective,theta0, ...
            Aineq,bineq,[],[],lb,ub,[],solverOptions);
        [nll,details]=negLogLikGroupedMoments( ...
            theta,momentData,model,likelihoodOptions);
        k=model.number_of_parameters; n=details.n_components;
        AIC=2*k+2*nll;
        if n>k+1, AICc=AIC+2*k*(k+1)/(n-k-1); else, AICc=Inf; end
        BIC=k*log(n)+2*nll;
        tolerance=1e-6.*max(1,ub-lb);
        lowerHit=theta-lb<=tolerance; upperHit=ub-theta<=tolerance;
        fit=struct('model_id',model.model_id,'parameter_names', ...
            {model.parameter_names},'parameters',theta,'lower_bounds',lb, ...
            'upper_bounds',ub,'bound_hits',struct('lower',lowerHit, ...
            'upper',upperHit,'any',any(lowerHit|upperHit)), ...
            'nll',nll,'logLik',-nll,'AIC',AIC,'AICc',AICc,'BIC',BIC, ...
            'k',k,'n_moment_rows',details.n_rows,'n_components',n, ...
            'likelihood_method','Gaussian grouped moments', ...
            'likelihood_details',details,'exitflag',exitflag, ...
            'output',output,'converged',exitflag>0 && isfinite(nll));
        ok=isfinite(nll) && nll<options.penalty && ...
            details.prediction_details.all_valid;
        if ~ok, message=string(details.failure_reason); end
    catch ME
        fit=[]; ok=false; message=string(ME.message);
    end
end

function value=safeGroupedObjective(theta,momentData,model,likeOptions,penalty)
    try
        value=negLogLikGroupedMoments(theta,momentData,model,likeOptions);
        if ~isfinite(value) || ~isreal(value), value=penalty; end
    catch
        value=penalty;
    end
end

function starts=retryStarts(model,theta)
    theta=theta(:).'; lb=double(model.lower_bounds(:).');
    ub=double(model.upper_bounds(:).'); starts=[theta;theta];
    gamma=find(strcmp(model.parameter_names,'gamma'),1);
    starts(2,gamma)=min(max(theta(gamma)+0.03,0.5),1);
    A=find(strcmp(model.parameter_names,'A'),1);
    if ~isempty(A), starts(2,A)=0.8*theta(A); end
    starts=min(max(starts,lb),ub);
end

function record=compactFit(fit,model,method,warningText)
    detailsValid=true; validityReason="";
    if isfield(fit,'likelihood_details')
        details=fit.likelihood_details;
        if isfield(details,'failure_reason')
            validityReason=string(details.failure_reason);
            detailsValid=all(strlength(validityReason)==0);
        end
        if isfield(details,'prediction_details')
            detailsValid=detailsValid && details.prediction_details.all_valid;
        end
    end
    record=struct('model_id',string(model.model_id), ...
        'method',string(method),'parameter_names',{fit.parameter_names}, ...
        'parameters',double(fit.parameters(:).'), ...
        'nll',fit.nll,'AICc',fit.AICc,'BIC',fit.BIC, ...
        'converged',logical(fit.converged),'valid', ...
        isfinite(fit.nll) && detailsValid && logical(fit.converged), ...
        'bound_hit',logical(fit.bound_hits.any), ...
        'bound_parameters',boundHitString(fit), ...
        'biological_region',classifyFit(model,fit), ...
        'warning',string(warningText)+validityReason);
end

function record=failedRecord(model,method,message)
    record=struct('model_id',string(model.model_id), ...
        'method',string(method),'parameter_names',{model.parameter_names}, ...
        'parameters',nan(1,numel(model.parameter_names)), ...
        'nll',Inf,'AICc',Inf,'BIC',Inf,'converged',false,'valid',false, ...
        'bound_hit',false,'bound_parameters',"unknown", ...
        'biological_region',"fit failed",'warning',string(message));
end

% =========================================================================
% Bootstrap summaries
% =========================================================================

function summary=summarizeModels(replicates,modelIDs,options)
    analysisNames=["A_full_transition";"B_subset_transition"; ...
        "C_subset_grouped_moments"];
    rows=cell(0,23);
    for a=1:3
        for q=1:numel(modelIDs)
            records=getRecords(replicates,a,q);
            valid=arrayfun(@(r) r.valid && isfinite(parameter(r,'gamma')),records);
            converged=arrayfun(@(r) r.converged,records);
            gamma=arrayfun(@(r) parameter(r,'gamma'),records);
            rValues=arrayfun(@(r) parameter(r,'r'),records);
            cValues=arrayfun(@(r) parameter(r,'c'),records);
            AValues=arrayfun(@(r) parameter(r,'A'),records);
            aValues=arrayfun(@(r) parameter(r,'a'),records);
            [gammaLow,gammaHigh]=percentileInterval(gamma(valid),options.confidence);
            [rLow,rHigh]=percentileInterval(rValues(valid),options.confidence);
            [cLow,cHigh]=percentileInterval(cValues(valid & isfinite(cValues)), ...
                options.confidence);
            [ALow,AHigh]=percentileInterval(AValues(valid & isfinite(AValues)), ...
                options.confidence);
            [aLow,aHigh]=percentileInterval(aValues(valid & isfinite(aValues)), ...
                options.confidence);
            regions=string({records(valid).biological_region});
            weakProbability=mean(regions=="threshold-free weak Allee slowing" | ...
                regions=="weak Allee slowing");
            inverseProbability=mean(regions=="inverse low-density effect");
            rows(end+1,:)={analysisNames(a),modelIDs(q),numel(records), ...
                nnz(valid),mean(converged),medianFinite(gamma(valid)), ...
                gammaLow,gammaHigh,medianFinite(rValues(valid)),rLow,rHigh, ...
                medianFinite(cValues(valid & isfinite(cValues))),cLow,cHigh, ...
                medianFinite(AValues(valid & isfinite(AValues))),ALow,AHigh, ...
                medianFinite(aValues(valid & isfinite(aValues))),aLow,aHigh, ...
                weakProbability,inverseProbability,mean([records.bound_hit])}; %#ok<AGROW>
        end
    end
    summary=cell2table(rows,'VariableNames',{'analysis','model_id', ...
        'n_replicates','n_valid','convergence_fraction','gamma_median', ...
        'gamma_ci_low','gamma_ci_high','r_median','r_ci_low','r_ci_high', ...
        'c_median','c_ci_low','c_ci_high','A_median','A_ci_low','A_ci_high', ...
        'a_median','a_ci_low','a_ci_high', ...
        'weak_region_probability','inverse_region_probability', ...
        'bound_hit_fraction'});
end

function summary=summarizeAlleeContrast(replicates,modelIDs,options)
    analysisNames=["A_full_transition";"B_subset_transition"; ...
        "C_subset_grouped_moments"];
    noIndices=find(ismember(modelIDs,["M01","M02"]));
    alleeIndices=find(ismember(modelIDs,["M05","M09"]));
    rows=cell(3,12);
    for a=1:3
        delta=nan(numel(replicates),1); winner=strings(numel(replicates),1);
        bestAllee=strings(numel(replicates),1);
        bestNo=strings(numel(replicates),1);
        for b=1:numel(replicates)
            fits=replicates{b}.fits(a,:);
            criteria=cellfun(@(r) r.AICc,fits);
            valid=cellfun(@(r) r.valid,fits);
            if ~all(any(valid(noIndices))) || ~all(any(valid(alleeIndices)))
                continue
            end
            [noValue,jNo]=min(criteria(noIndices));
            [alleeValue,jAllee]=min(criteria(alleeIndices));
            delta(b)=noValue-alleeValue;
            bestNo(b)=modelIDs(noIndices(jNo));
            bestAllee(b)=modelIDs(alleeIndices(jAllee));
            [~,jWinner]=min(criteria); winner(b)=modelIDs(jWinner);
        end
        valid=isfinite(delta); [low,high]=percentileInterval( ...
            delta(valid),options.confidence);
        rows(a,:)={analysisNames(a),nnz(valid),medianFinite(delta(valid)), ...
            low,high,mean(delta(valid)>0),mean(delta(valid)>6), ...
            mean(winner(valid)=="M05"),mean(winner(valid)=="M09"), ...
            modeString(bestAllee(valid)),modeString(bestNo(valid)), ...
            "positive delta favors Allee"};
    end
    summary=cell2table(rows,'VariableNames',{'analysis','n_valid', ...
        'delta_AICc_noAllee_minus_Allee_median','delta_ci_low', ...
        'delta_ci_high','probability_Allee_favored', ...
        'probability_delta_exceeds_6','selection_probability_M05', ...
        'selection_probability_M09','modal_best_Allee_model', ...
        'modal_best_noAllee_model','sign_convention'});
end

function summary=summarizeFactorialEffects(replicates,modelIDs,options)
    m05=find(modelIDs=="M05",1);
    gammaA=getParameterVector(replicates,1,m05,'gamma');
    gammaB=getParameterVector(replicates,2,m05,'gamma');
    gammaC=getParameterVector(replicates,3,m05,'gamma');
    effects={gammaB-gammaA;gammaC-gammaB};
    comparison=["A versus B";"B versus C"];
    factor=["initial-condition coverage";"likelihood target"];
    paired_same_well_draw=[false;true];
    estimate=nan(2,1); ciLow=nan(2,1); ciHigh=nan(2,1);
    probabilityNegative=nan(2,1); nValid=zeros(2,1);
    for q=1:2
        values=effects{q}; valid=isfinite(values); nValid(q)=nnz(valid);
        estimate(q)=medianFinite(values(valid));
        [ciLow(q),ciHigh(q)]=percentileInterval(values(valid),options.confidence);
        probabilityNegative(q)=mean(values(valid)<0);
    end
    summary=table(comparison,factor,paired_same_well_draw,nValid,estimate, ...
        ciLow,ciHigh,probabilityNegative, ...
        'VariableNames',{'comparison','factor_changed', ...
        'paired_same_well_draw','n_valid','gamma_shift_median', ...
        'gamma_shift_ci_low','gamma_shift_ci_high', ...
        'probability_gamma_shift_negative'});
end

function records=getRecords(replicates,analysisIndex,modelIndex)
    records=repmat(replicates{1}.fits{analysisIndex,modelIndex}, ...
        numel(replicates),1);
    for b=1:numel(replicates)
        records(b)=replicates{b}.fits{analysisIndex,modelIndex};
    end
end

function values=getParameterVector(replicates,analysisIndex,modelIndex,name)
    values=nan(numel(replicates),1);
    for b=1:numel(replicates)
        record=replicates{b}.fits{analysisIndex,modelIndex};
        if record.valid, values(b)=parameter(record,name); end
    end
end

% =========================================================================
% Formal profile/Hessian versus bootstrap intervals
% =========================================================================

function summary=buildFormalUncertaintySummary( ...
        data,A,B,C,registry,bootstrapSummary,options)
    selectedIDs=["M05","M09"];
    subsetTransitions=subsetTransitionData(data.transitions,[2 4 10]);
    [subsetMomentData,~]=buildGroupedMomentData(struct('raw',data.raw), ...
        struct('initial_conditions',[2 4 10]));
    rows=cell(0,12);
    for a=1:3
        for id=selectedIDs
            model=registry(strcmp({registry.model_id},char(id)));
            if a==1
                fit=A.fits{find(string(A.modelIDs(:))==id,1)};
                tableSource=A.summary; transitions=data.transitions;
                hessian=parameterUncertainty(model,fit,transitions, ...
                    hessianOptions(options));
            elseif a==2
                fit=B.fits{find(string(B.modelIDs(:))==id,1)};
                tableSource=B.subsetSummary; transitions=subsetTransitions;
                hessian=parameterUncertainty(model,fit,transitions, ...
                    hessianOptions(options));
            else
                fit=C.primaryFits{find(string(C.modelIDs(:))==id,1)};
                tableSource=C.primarySummary;
                hessian=groupedHessian(model,fit,subsetMomentData,options);
            end
            tableRow=tableSource(tableSource.model_id==id,:);
            gammaIndex=find(strcmp(fit.parameter_names,'gamma'),1);
            bootRow=bootstrapSummary(bootstrapSummary.analysis== ...
                analysisLabel(a) & bootstrapSummary.model_id==id,:);
            rows(end+1,:)={analysisLabel(a),id,tableRow.gamma, ...
                tableRow.gamma_CI_low,tableRow.gamma_CI_high, ...
                hessian.wald_ci(gammaIndex,1),hessian.wald_ci(gammaIndex,2), ...
                hessian.reliable,hessian.condition_number, ...
                bootRow.gamma_median,bootRow.gamma_ci_low, ...
                bootRow.gamma_ci_high}; %#ok<AGROW>
        end
    end
    summary=cell2table(rows,'VariableNames',{'analysis','model_id', ...
        'gamma_hat','formal_profile_low','formal_profile_high', ...
        'hessian_wald_low','hessian_wald_high','hessian_reliable', ...
        'hessian_condition_number','bootstrap_gamma_median', ...
        'bootstrap_gamma_low','bootstrap_gamma_high'});
end

function label=analysisLabel(index)
    labels=["A_full_transition","B_subset_transition", ...
        "C_subset_grouped_moments"];
    label=labels(index);
end

function optionsOut=hessianOptions(options)
    optionsOut=struct('confidence',options.confidence,'ait_order',2, ...
        'zero_policy','exclude','state_floor',options.state_floor, ...
        'max_trim_fraction',options.max_trim_fraction, ...
        'max_standardized_drift',options.max_standardized_drift, ...
        'penalty',options.penalty,'ordering_gap',options.ordering_gap);
end

function hessian=groupedHessian(model,fit,momentData,options)
    theta=fit.parameters(:).'; lb=fit.lower_bounds(:).';
    ub=fit.upper_bounds(:).'; pairs=hyperPairs(model);
    transformOptions=struct('ordered_pairs',pairs, ...
        'ordering_gap',options.ordering_gap);
    z=transformParameters(theta,lb,ub,'to_unbounded',transformOptions);
    likeOptions=struct('weight_mean',1,'weight_variance',1, ...
        'penalty',options.penalty,'prediction_options', ...
        struct('method','closure','closure_step_hours',4));
    objective=@(value) groupedObjectiveZ(value,lb,ub,transformOptions, ...
        momentData,model,likeOptions,options.penalty);
    [H,~]=finiteHessianLocal(objective,z,2e-3); H=(H+H')./2;
    eigenvalues=eig(H); positive=all(isfinite(eigenvalues)) && ...
        all(eigenvalues>1e-8);
    positiveEigen=eigenvalues(eigenvalues>1e-8);
    if isempty(positiveEigen), conditionNumber=Inf;
    else, conditionNumber=max(abs(eigenvalues))/min(positiveEigen); end
    covarianceZ=pinv(H,1e-10);
    J=transformJacobianLocal(z,lb,ub,transformOptions,1e-4);
    covariance=J*covarianceZ*J'; covariance=(covariance+covariance')/2;
    se=sqrt(max(diag(covariance),0)).';
    critical=sqrt(2)*erfinv(options.confidence);
    ciLow=max(lb,theta-critical*se); ciHigh=min(ub,theta+critical*se);
    hit=fit.bound_hits.lower | fit.bound_hits.upper;
    reliable=positive && conditionNumber<=1e10 && ~any(hit) && ...
        all(isfinite(se));
    hessian=struct('wald_ci',[ciLow(:),ciHigh(:)], ...
        'condition_number',conditionNumber,'reliable',reliable, ...
        'eigenvalues',eigenvalues,'covariance',covariance);
end

function value=groupedObjectiveZ(z,lb,ub,transformOptions, ...
        momentData,model,likeOptions,penalty)
    theta=transformParameters(z,lb,ub,'to_bounded',transformOptions);
    value=safeGroupedObjective(theta,momentData,model,likeOptions,penalty);
end

function [H,g]=finiteHessianLocal(fun,z,h)
    z=z(:); k=numel(z); H=nan(k); g=nan(k,1); f0=fun(z.');
    plus=nan(k,1); minus=nan(k,1);
    for i=1:k
        e=zeros(k,1); e(i)=h;
        plus(i)=fun((z+e).'); minus(i)=fun((z-e).');
        H(i,i)=(plus(i)-2*f0+minus(i))/h^2;
        g(i)=(plus(i)-minus(i))/(2*h);
    end
    for i=1:k
        for j=i+1:k
            ei=zeros(k,1); ej=zeros(k,1); ei(i)=h; ej(j)=h;
            value=(fun((z+ei+ej).')-fun((z+ei-ej).')- ...
                fun((z-ei+ej).')+fun((z-ei-ej).'))/(4*h^2);
            H(i,j)=value; H(j,i)=value;
        end
    end
end

function J=transformJacobianLocal(z,lb,ub,transformOptions,h)
    theta=transformParameters(z,lb,ub,'to_bounded',transformOptions);
    J=nan(numel(theta),numel(z));
    for j=1:numel(z)
        e=zeros(size(z)); e(j)=h;
        plus=transformParameters(z+e,lb,ub,'to_bounded',transformOptions);
        minus=transformParameters(z-e,lb,ub,'to_bounded',transformOptions);
        J(:,j)=((plus-minus)/(2*h)).';
    end
end

function subset=subsetTransitionData(transitions,N0)
    mask=ismember(double(transitions.initial_condition),N0);
    fields=fieldnames(transitions); subset=struct();
    for q=1:numel(fields)
        value=transitions.(fields{q});
        if size(value,1)==numel(mask), subset.(fields{q})=value(mask,:);
        else, subset.(fields{q})=value; end
    end
end

% =========================================================================
% Small utilities, validation, and display
% =========================================================================

function value=parameter(record,name)
    index=find(strcmp(record.parameter_names,name),1);
    if isempty(index), value=NaN; else, value=record.parameters(index); end
end

function region=classifyFit(model,fit)
    switch model.allee_type
        case 'none'
            region="no Allee factor";
        case 'weak'
            a=fit.parameters(strcmp(fit.parameter_names,'a'));
            if a>1e-4, region="weak Allee slowing";
            else, region="weak factor collapsed to no-Allee"; end
        case 'strong'
            A=fit.parameters(strcmp(fit.parameter_names,'A'));
            if A>1e-6, region="positive strong threshold";
            else, region="threshold collapsed to zero"; end
        case 'strong_weak'
            A=fit.parameters(strcmp(fit.parameter_names,'A'));
            a=fit.parameters(strcmp(fit.parameter_names,'a'));
            if A>1e-6
                region="positive strong threshold";
            elseif A+a>1e-6
                region="threshold-free weak Allee slowing";
            elseif abs(A+a)<=1e-6
                region="no-Allee limit";
            else
                region="inverse low-density effect";
            end
        otherwise
            region="exploratory two-threshold factor";
    end
end

function [A,b]=hyperConstraint(model,gap)
    A=zeros(0,numel(model.parameter_names)); b=zeros(0,1);
    if strcmp(model.allee_type,'hyper')
        i=find(strcmp(model.parameter_names,'A1'),1);
        j=find(strcmp(model.parameter_names,'A2'),1);
        A=zeros(1,numel(model.parameter_names)); A(i)=1; A(j)=-1; b=-gap;
    end
end

function pairs=hyperPairs(model)
    pairs=zeros(0,2);
    if strcmp(model.allee_type,'hyper')
        pairs=[find(strcmp(model.parameter_names,'A1'),1), ...
            find(strcmp(model.parameter_names,'A2'),1)];
    end
end

function text=boundHitString(fit)
    hit=fit.bound_hits.lower | fit.bound_hits.upper;
    if any(hit), text=string(strjoin(fit.parameter_names(hit),','));
    else, text="none"; end
end

function [low,high]=percentileInterval(values,confidence)
    values=sort(values(isfinite(values)));
    if isempty(values), low=NaN; high=NaN; return; end
    alpha=(1-confidence)/2;
    low=linearQuantile(values,alpha);
    high=linearQuantile(values,1-alpha);
end

function value=linearQuantile(values,p)
    if numel(values)==1, value=values; return; end
    position=1+(numel(values)-1)*p;
    lower=floor(position); upper=ceil(position);
    if lower==upper, value=values(lower);
    else
        fraction=position-lower;
        value=values(lower)+fraction*(values(upper)-values(lower));
    end
end

function value=medianFinite(values)
    values=values(isfinite(values));
    if isempty(values), value=NaN; else, value=median(values); end
end

function value=modeString(values)
    values=values(strlength(values)>0);
    if isempty(values), value="none"; return; end
    uniqueValues=unique(values); counts=arrayfun(@(x) nnz(values==x),uniqueValues);
    [~,index]=max(counts); value=uniqueValues(index);
end

function validateFinalResults(results,modelIDs,options)
    assert(height(results.factorial_summary)==3);
    assert(height(results.model_bootstrap_summary)==3*numel(modelIDs));
    assert(height(results.allee_bootstrap_summary)==3);
    assert(height(results.effect_bootstrap_summary)==2);
    assert(height(results.formal_uncertainty_summary)==6);
    assert(all(results.model_bootstrap_summary.n_replicates== ...
        options.n_bootstrap));
    assert(all(results.model_bootstrap_summary.n_valid>= ...
        0.8*options.n_bootstrap),'Fewer than 80%% valid bootstrap fits.');
    assert(all(results.allee_bootstrap_summary.n_valid>= ...
        0.8*options.n_bootstrap));
    assert(results.artifact_audit.output_pairs_verified && ...
        results.artifact_audit.all_figure_pairs_verified);
    assert(all(cellfun(@(r) r.B_C_share_identical_well_draw, ...
        results.replicate_results)));
end

function displayResults(results)
    fprintf('\n=== Factorial point-estimate comparison ===\n');
    disp(results.factorial_summary);
    fprintf('\n=== Whole-well bootstrap gamma summaries ===\n');
    rows=ismember(results.model_bootstrap_summary.model_id,["M05","M09"]);
    disp(results.model_bootstrap_summary(rows,{'analysis','model_id', ...
        'n_valid','convergence_fraction','gamma_median','gamma_ci_low', ...
        'gamma_ci_high','weak_region_probability', ...
        'inverse_region_probability'}));
    fprintf('\n=== Whole-well bootstrap Allee/no-Allee comparison ===\n');
    disp(results.allee_bootstrap_summary);
    fprintf('\n=== Bootstrap factorial gamma effects ===\n');
    disp(results.effect_bootstrap_summary);
    fprintf('\n=== Formal/Hessian/bootstrap gamma intervals ===\n');
    disp(results.formal_uncertainty_summary);
    fprintf(['\nPart 5 complete. Temporary checkpoint: %s\n', ...
        'No Prompt-11 files were created.\n'],results.options.checkpoint_file);
end
