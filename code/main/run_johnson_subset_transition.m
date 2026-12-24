function results = run_johnson_subset_transition(userOptions)
%RUN_JOHNSON_SUBSET_TRANSITION Free-gamma grid on N0={2,4,10} wells.
%
% Prompt 10, Part 3. Fit M01--M10 to the 114-well Johnson initial-condition
% subset using the same individual four-hour, positive-endpoint, order-2
% Ait-Sahalia likelihood protocol as Part 2. The saved CSV contains the
% subset results and matched full-data fields; it never subtracts raw log
% likelihoods or raw information criteria across datasets.
%
% Authorized outputs:
%   outputs/fullgrid_johnson_subset_transition_summary.mat
%   outputs/fullgrid_johnson_subset_transition_summary.csv
%   figures/uncertainty/johnson_subset_transition/*.png, *.pdf

    if nargin<1 || isempty(userOptions), userOptions=struct(); end
    options=defaults(userOptions);

    thisDir=fileparts(mfilename('fullpath'));
    phase2Root=fullfile(thisDir,'..','..');
    addpath(fullfile(phase2Root,'code','models'));
    addpath(fullfile(phase2Root,'code','likelihood'));

    processedFile=fullfile(phase2Root,'data','processed','bt474_clean.mat');
    layer1File=fullfile(phase2Root,'outputs','layer1_fit_summary.mat');
    layer2File=fullfile(phase2Root,'outputs','layer2_fit_summary.mat');
    fullGridFile=fullfile(phase2Root,'outputs', ...
        'fullgrid_full_transition_summary.mat');
    outputFile=fullfile(phase2Root,'outputs', ...
        'fullgrid_johnson_subset_transition_summary.mat');
    csvFile=fullfile(phase2Root,'outputs', ...
        'fullgrid_johnson_subset_transition_summary.csv');
    figureDir=fullfile(phase2Root,'figures','uncertainty', ...
        'johnson_subset_transition');
    required={processedFile,layer1File,layer2File,fullGridFile};
    assert(all(isfile(required)), ...
        'run_johnson_subset_transition:missingInputs', ...
        'Processed data, Layers 1--2, and completed Part 2 are required.');
    if ~isfolder(figureDir), mkdir(figureDir); end

    if options.reuse_saved_results && isfile(outputFile)
        saved=load(outputFile);
        status=getSavedStatus(saved);
        assert(~isempty(status) && status.complete, ...
            'run_johnson_subset_transition:incompleteSaved', ...
            'The saved Part-3 archive is an incomplete checkpoint.');
        figureFiles=makeFigures(saved.subsetSummary,saved.gammaProfiles, ...
            saved.matchedComparison,figureDir);
        results=assembleResults(saved,outputFile,csvFile,figureFiles);
        fprintf('Regenerated %d Part-3 figure files from saved results.\n', ...
            numel(figureFiles));
        return
    end

    data=load(processedFile,'raw','transitions','diagnostics','meta');
    [transitions,subsetAudit,subsetTrajectoryIDs]=buildSubset(data,options);
    layer1=load(layer1File,'reportedFits');
    layer2=load(layer2File,'reportedFits');
    fullData=load(fullGridFile,'fits','summary','modelIDs','gammaProfiles', ...
        'analysisStatus','provenance');
    assert(fullData.analysisStatus.complete, ...
        'run_johnson_subset_transition:part2Incomplete', ...
        'Prompt 10 Part 2 must be complete before Part 3.');

    registry=getModelRegistry('layer3','c');
    modelIDs=string({registry.model_id}).';
    assert(isequal(modelIDs,compose("M%02d",(1:10).')));
    [fits,gammaProfiles,analysisStatus]=initializeState( ...
        outputFile,modelIDs,options);
    provenance=makeProvenance(processedFile,layer1File,layer2File, ...
        fullGridFile,subsetAudit,subsetTrajectoryIDs,options);
    saveCheckpoint(outputFile,registry,modelIDs,fits,gammaProfiles, ...
        subsetAudit,subsetTrajectoryIDs,options,provenance,analysisStatus);

    fprintf('\n============================================================\n');
    fprintf('PROMPT 10 PART 3: Johnson subset, individual transitions\n');
    fprintf('N0={2,4,10}: 114 wells; 9,890 total transitions\n');
    fprintf('9,858 common positive-endpoint transitions\n');
    fprintf('All ten models fitted anew; Part-2 estimates are starts only\n');
    fprintf('============================================================\n');
    disp(subsetAudit);

    fitOptions=commonFitOptions(options);
    for q=1:numel(modelIDs)
        if ~isempty(fits{q}), continue; end
        model=registry(q); id=modelIDs(q);
        fullFit=findFullFit(fullData,id);
        fixed1=findSavedFit(layer1,id);
        fixedHalf=findSavedFit(layer2,id);
        starts=buildSubsetStarts(model,fullFit,fixed1,fixedHalf, ...
            options.gamma_preview,options.free_n_starts, ...
            options.seed+100*q);
        localOptions=fitOptions;
        localOptions.seed=options.seed+100*q;
        fprintf(['\nSubset free-gamma fit %s (%d parameters, %d ', ...
            'screened starts; %d-basin polish) ...\n'],id, ...
            model.number_of_parameters,size(starts,1), ...
            options.polish_n_starts);
        fit=stagedFitOneModel(model,transitions,starts, ...
            localOptions,options);
        fits{q}=fit;
        analysisStatus.fit_complete(q)=true;
        analysisStatus.last_completed="fit "+id;
        analysisStatus.updated=datetime('now','TimeZone','local');
        saveCheckpoint(outputFile,registry,modelIDs,fits,gammaProfiles, ...
            subsetAudit,subsetTrajectoryIDs,options,provenance,analysisStatus);
        fprintf('  NLL %.8f; gamma %.8f; reliable=%d; %s\n', ...
            fit.nll,parameterValue(fit,'gamma'),isReliable(fit,options), ...
            biologicalRegion(model,fit));
    end

    for q=1:numel(modelIDs)
        model=registry(q); id=modelIDs(q); fit=fits{q};
        existing=profileComplete(gammaProfiles(q));
        if existing && fit.nll-gammaProfiles(q).best_nll<= ...
                options.profile_gap_tolerance
            continue
        end
        fullFit=findFullFit(fullData,id);
        fixed1=findSavedFit(layer1,id);
        fixedHalf=findSavedFit(layer2,id);
        baseStarts=buildSubsetStarts(model,fullFit,fixed1,fixedHalf, ...
            options.gamma_preview,options.profile_start_count, ...
            options.seed+500+q);
        if existing
            profile=gammaProfiles(q);
            fprintf('\nReconciling %s profile gap %.6g ...\n', ...
                id,fit.nll-profile.best_nll);
        else
            fprintf('\nProfiling gamma for subset %s ...\n',id);
            profile=profileGamma(model,fit,transitions,fitOptions, ...
                options,baseStarts);
        end
        round=0;
        while profile.best_nll<fit.nll-options.profile_gap_tolerance && ...
                round<options.max_profile_polish_rounds
            round=round+1;
            fprintf('  Reconciliation %d/%d: NLL gap %.6g ...\n', ...
                round,options.max_profile_polish_rounds, ...
                fit.nll-profile.best_nll);
            localOptions=fitOptions;
            localOptions.seed=options.seed+900+100*round+q;
            candidateStarts=uniqueStarts([profile.best_parameters; ...
                fit.parameters;baseStarts],model);
            candidateStarts=candidateStarts(1:min( ...
                options.profile_polish_starts,size(candidateStarts,1)),:);
            localOptions.start_points=candidateStarts;
            localOptions.n_starts=size(candidateStarts,1);
            localOptions.max_iterations=options.profile_polish_max_iterations;
            localOptions.max_function_evaluations= ...
                options.profile_polish_max_function_evaluations;
            candidate=fitOneModel(model,transitions,localOptions);
            if candidate.nll<fit.nll
                fits{q}=candidate;
                fit=candidate;
            end
            profile=profileGamma(model,fit,transitions,fitOptions, ...
                options,baseStarts);
        end
        gammaProfiles(q)=profile;
        analysisStatus.profile_complete(q)=true;
        analysisStatus.last_completed="gamma profile "+id;
        analysisStatus.updated=datetime('now','TimeZone','local');
        saveCheckpoint(outputFile,registry,modelIDs,fits,gammaProfiles, ...
            subsetAudit,subsetTrajectoryIDs,options,provenance,analysisStatus);
        fprintf('  gamma %.7f; 95%% profile [%s, %s]; %s\n', ...
            profile.gamma_hat,formatNumber(profile.ci_low), ...
            formatNumber(profile.ci_high),profile.status);
    end

    subsetSummary=summarizeFits(registry,fits,gammaProfiles,options);
    matchedComparison=buildMatchedComparison(subsetSummary,fullData.summary);
    conclusion=buildConclusion(subsetSummary,fullData.summary, ...
        matchedComparison);
    analysisStatus.complete=true;
    analysisStatus.last_completed="complete";
    analysisStatus.updated=datetime('now','TimeZone','local');
    provenance.completed=analysisStatus.updated;

    writetable(matchedComparison,csvFile);
    figureFiles=makeFigures(subsetSummary,gammaProfiles, ...
        matchedComparison,figureDir);
    save(outputFile,'registry','modelIDs','fits','gammaProfiles', ...
        'subsetSummary','matchedComparison','subsetAudit', ...
        'subsetTrajectoryIDs','conclusion','options','provenance', ...
        'analysisStatus','figureFiles','-v7.3');
    validateFinalArtifacts(outputFile,csvFile,figureFiles,subsetSummary, ...
        matchedComparison,fits,gammaProfiles,transitions,subsetAudit);

    saved=load(outputFile);
    results=assembleResults(saved,outputFile,csvFile,figureFiles);
    displaySummary(subsetSummary,matchedComparison,conclusion);
    fprintf('Saved %s\nSaved %s\n',outputFile,csvFile);
end

% =========================================================================
% Configuration, data audit, checkpoint, and provenance
% =========================================================================

function options=defaults(user)
    options=struct( ...
        'seed',20260803, ...
        'initial_conditions',[2 4 10], ...
        'free_n_starts',12, ...
        'max_iterations',1400, ...
        'max_function_evaluations',14000, ...
        'screen_max_iterations',120, ...
        'screen_max_function_evaluations',1200, ...
        'polish_n_starts',3, ...
        'polish_max_iterations',800, ...
        'polish_max_function_evaluations',8000, ...
        'profile_points',9, ...
        'profile_start_count',6, ...
        'profile_optimizer_starts',1, ...
        'profile_max_iterations',120, ...
        'profile_max_evaluations',1200, ...
        'profile_gap_tolerance',1e-3, ...
        'max_profile_polish_rounds',2, ...
        'profile_polish_starts',3, ...
        'profile_polish_max_iterations',400, ...
        'profile_polish_max_function_evaluations',4000, ...
        'profile_confidence',0.95, ...
        'ait_order',2, ...
        'zero_policy','exclude', ...
        'state_floor',0.5, ...
        'max_trim_fraction',0.01, ...
        'max_standardized_drift',1, ...
        'validity_fraction',0.98, ...
        'ordering_gap',1e-8, ...
        'penalty',1e100, ...
        'gamma_preview',0.65228, ...
        'support_delta_AICc',6, ...
        'improvement_tolerance',1e-4, ...
        'resume_checkpoint',true, ...
        'reuse_saved_results',false);
    names=fieldnames(user);
    for q=1:numel(names), options.(names{q})=user.(names{q}); end
    assert(isequal(double(options.initial_conditions(:).'),[2 4 10]), ...
        'Part 3 is prespecified for N0={2,4,10}.');
    validateattributes(options.profile_points,{'numeric'}, ...
        {'scalar','integer','>=',7});
end

function [subset,audit,ids]=buildSubset(data,options)
    trans=data.transitions;
    required={'trajectory_id','initial_condition','time_from_hours', ...
        'dt_hours','x_from','x_to'};
    assert(all(isfield(trans,required)), ...
        'run_johnson_subset_transition:transitionFields', ...
        'Processed transition fields are incomplete.');
    mask=ismember(double(trans.initial_condition(:)), ...
        options.initial_conditions);
    fields={'trajectory_id','initial_condition','time_from_hours', ...
        'dt_hours','x_from','x_to','delta_x','per_capita_increment', ...
        'transition_to_zero'};
    subset=struct();
    for q=1:numel(fields)
        if isfield(trans,fields{q})
            value=trans.(fields{q});
            subset.(fields{q})=value(mask,:);
        end
    end
    ids=unique(double(subset.trajectory_id(:)),'stable');
    n0=double(options.initial_conditions(:));
    n_wells=zeros(3,1); n_transitions_total=zeros(3,1);
    n_positive_endpoints=zeros(3,1); n_excluded_nonpositive=zeros(3,1);
    rawN0=double([data.raw.traj.N0]).';
    for q=1:3
        row=subset.initial_condition==n0(q);
        n_wells(q)=nnz(rawN0==n0(q));
        n_transitions_total(q)=nnz(row);
        positive=row & subset.x_from>0 & subset.x_to>0;
        n_positive_endpoints(q)=nnz(positive);
        n_excluded_nonpositive(q)=nnz(row)-nnz(positive);
    end
    audit=table(n0,n_wells,n_transitions_total,n_positive_endpoints, ...
        n_excluded_nonpositive,'VariableNames',{'N0','n_wells', ...
        'n_transitions_total','n_positive_endpoints', ...
        'n_excluded_nonpositive'});
    assert(sum(audit.n_wells)==114);
    assert(sum(audit.n_transitions_total)==9890);
    assert(sum(audit.n_positive_endpoints)==9858);
    assert(numel(ids)==114);
    assert(all(abs(subset.dt_hours-4)<1e-10));
    assert(isequal(audit.n_wells,[54;24;36]));
    assert(isequal(audit.n_transitions_total,[4741;2152;2997]));
    assert(isequal(audit.n_positive_endpoints,[4709;2152;2997]));
end

function [fits,profiles,status]=initializeState(outputFile,modelIDs,options)
    fits=cell(10,1);
    profiles=repmat(emptyGammaProfile(),10,1);
    status=struct('complete',false,'fit_complete',false(10,1), ...
        'profile_complete',false(10,1),'last_completed',"initialized", ...
        'updated',datetime('now','TimeZone','local'));
    if options.resume_checkpoint && isfile(outputFile)
        saved=load(outputFile);
        savedStatus=getSavedStatus(saved);
        if ~isempty(savedStatus) && isfield(saved,'modelIDs') && ...
                isequal(string(saved.modelIDs(:)),modelIDs)
            if isfield(saved,'fits'), fits=saved.fits; end
            if isfield(saved,'gammaProfiles')
                profiles=saved.gammaProfiles;
            end
            status=savedStatus;
            fprintf('Resuming Part-3 checkpoint: %s.\n', ...
                status.last_completed);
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

function provenance=makeProvenance(processedFile,layer1File,layer2File, ...
        fullGridFile,audit,ids,options)
    provenance=struct();
    provenance.analysis_role= ...
        "secondary sensitivity B: Johnson subset, individual transitions";
    provenance.created=datetime('now','TimeZone','local');
    provenance.processed_data_file=string(processedFile);
    provenance.layer1_file=string(layer1File);
    provenance.layer2_file=string(layer2File);
    provenance.full_grid_file=string(fullGridFile);
    provenance.initial_conditions=options.initial_conditions;
    provenance.trajectory_ids=ids;
    provenance.n_wells=sum(audit.n_wells);
    provenance.n_transitions_total=sum(audit.n_transitions_total);
    provenance.n_transitions_positive= ...
        sum(audit.n_positive_endpoints);
    provenance.n_excluded_nonpositive= ...
        sum(audit.n_excluded_nonpositive);
    provenance.likelihood=sprintf( ...
        'Ait-Sahalia order %d positive-state expansion',options.ait_order);
    provenance.full_data_fits_used_as_starts_only=true;
    provenance.raw_cross_dataset_likelihood_comparison=false;
    provenance.matlab_version=version;
    provenance.matlab_release=version('-release');
end

function saveCheckpoint(file,registry,modelIDs,fits,gammaProfiles, ...
        subsetAudit,subsetTrajectoryIDs,options,provenance,analysisStatus)
    save(file,'registry','modelIDs','fits','gammaProfiles','subsetAudit', ...
        'subsetTrajectoryIDs','options','provenance','analysisStatus','-v7.3');
end

% =========================================================================
% Starts and staged fitting
% =========================================================================

function fitOptions=commonFitOptions(options)
    fitOptions=struct('likelihood','aitsahalia', ...
        'ait_order',options.ait_order,'n_starts',options.free_n_starts, ...
        'seed',options.seed,'use_fmincon',true,'fallback_on_error',true, ...
        'display','off','max_iterations',options.max_iterations, ...
        'max_function_evaluations',options.max_function_evaluations, ...
        'optimality_tolerance',1e-8,'step_tolerance',1e-10, ...
        'function_tolerance',1e-8,'ordering_gap',options.ordering_gap, ...
        'penalty',options.penalty,'zero_policy',options.zero_policy, ...
        'state_floor',options.state_floor, ...
        'max_trim_fraction',options.max_trim_fraction, ...
        'max_standardized_drift',options.max_standardized_drift);
end

function fit=stagedFitOneModel(model,transitions,starts,fitOptions,options)
    screenOptions=fitOptions;
    screenOptions.start_points=starts;
    screenOptions.n_starts=size(starts,1);
    screenOptions.max_iterations=options.screen_max_iterations;
    screenOptions.max_function_evaluations= ...
        options.screen_max_function_evaluations;
    screen=fitOneModel(model,transitions,screenOptions);
    finite=isfinite(screen.all_nll) & screen.all_nll<fitOptions.penalty;
    candidates=screen.all_parameters(finite,:);
    values=screen.all_nll(finite);
    if isempty(candidates)
        fit=screen;
        fit.staged_fitting=true;
        fit.staged_n_starts_total=size(starts,1);
        fit.staged_polish_starts=0;
        return
    end
    [~,order]=sort(values);
    candidates=uniqueStarts([screen.parameters;candidates(order,:)],model);
    candidates=candidates(1:min(options.polish_n_starts,size(candidates,1)),:);
    polishOptions=fitOptions;
    polishOptions.start_points=candidates;
    polishOptions.n_starts=size(candidates,1);
    polishOptions.max_iterations=options.polish_max_iterations;
    polishOptions.max_function_evaluations= ...
        options.polish_max_function_evaluations;
    polish=fitOneModel(model,transitions,polishOptions);
    if polish.nll<=screen.nll, fit=polish; else, fit=screen; end
    fit.staged_fitting=true;
    fit.staged_n_starts_total=size(starts,1);
    fit.staged_polish_starts=size(candidates,1);
    fit.screening_best_nll=screen.nll;
    fit.polishing_best_nll=polish.nll;
    fit.screening_all_nll=screen.all_nll;
    fit.screening_all_exitflags=screen.all_exitflags;
end

function starts=buildSubsetStarts(model,fullFit,fixed1,fixedHalf, ...
        gammaPreview,targetCount,seed)
    starts=[fullFit.parameters;mapFixedFit(fixedHalf,model,0.5); ...
        mapFixedFit(fixed1,model,1);model.default_initial_guess];
    meanStart=0.5.*(starts(2,:)+starts(3,:));
    meanStart(strcmp(model.parameter_names,'gamma'))= ...
        min(max(gammaPreview,0.5),1);
    starts(end+1,:)=meanStart;
    aIndex=find(strcmp(model.parameter_names,'A'),1);
    if ~isempty(aIndex) && strcmp(model.allee_type,'strong_weak')
        base=starts;
        zeroA=base; zeroA(:,aIndex)=0;
        positiveA=base; positiveA(:,aIndex)=max(abs(base(:,aIndex)),1);
        negativeA=base; negativeA(:,aIndex)=-max(abs(base(:,aIndex)),1);
        starts=[starts;zeroA;positiveA;negativeA];
    end
    starts=expandStarts(starts,model,targetCount,seed);
end

function theta=mapFixedFit(fit,model,gamma)
    theta=model.default_initial_guess;
    for q=1:numel(model.parameter_names)
        name=model.parameter_names{q};
        if strcmp(name,'gamma')
            theta(q)=gamma;
        else
            source=find(strcmp(fit.parameter_names,name),1);
            assert(~isempty(source),'Missing parameter %s in fixed fit.',name);
            theta(q)=fit.parameters(source);
        end
    end
    theta=min(max(theta,model.lower_bounds),model.upper_bounds);
    theta(strcmp(model.parameter_names,'gamma'))=gamma;
end

function starts=expandStarts(starts,model,targetCount,seed)
    starts=uniqueStarts(starts,model);
    lb=double(model.lower_bounds(:).'); ub=double(model.upper_bounds(:).');
    pairs=hyperPairs(model);
    transformOptions=struct('ordered_pairs',pairs,'ordering_gap',1e-8);
    rng(seed,'twister'); base=starts; attempt=0;
    while size(starts,1)<targetCount && attempt<20*targetCount
        attempt=attempt+1;
        row=base(mod(attempt-1,size(base,1))+1,:);
        z=transformParameters(row,lb,ub,'to_unbounded',transformOptions);
        scale=0.35+0.15*mod(attempt,5);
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
% Gamma profiling
% =========================================================================

function profile=profileGamma(model,fit,transitions,fitOptions,options,baseStarts)
    gammaIndex=find(strcmp(model.parameter_names,'gamma'),1);
    gammaHat=fit.parameters(gammaIndex);
    coarseGrid=linspace(0.5,1,options.profile_points).';
    if gammaHat<=0.500001
        localGrid=0.5+[0;5e-5;1e-4;2.5e-4;5e-4;1e-3; ...
            2.5e-3;5e-3;1e-2;2e-2];
    elseif gammaHat>=0.999999
        localGrid=1-[2e-2;1e-2;5e-3;2.5e-3;1e-3;5e-4; ...
            2.5e-4;1e-4;5e-5;0];
    else
        localGrid=gammaHat+[-0.015;-0.01;-0.0075;-0.005;-0.0025; ...
            0;0.0025;0.005;0.0075;0.01;0.015];
    end
    grid=unique(round(min(max([coarseGrid;localGrid;gammaHat;0.5;1], ...
        0.5),1),12));
    n=numel(grid); nll=inf(n,1);
    theta=nan(n,numel(fit.parameters)); exitflag=nan(n,1);
    [~,order]=sort(abs(grid-gammaHat)); warm=fit.parameters;
    for s=1:n
        j=order(s);
        fprintf('    gamma point %d/%d: %.7f\n',s,n,grid(j));
        starts=uniqueStarts([warm;fit.parameters;baseStarts],model);
        [theta(j,:),nll(j),exitflag(j)]=fitAtFixedGamma( ...
            model,transitions,grid(j),starts,fitOptions,options);
        if isfinite(nll(j)) && nll(j)<fitOptions.penalty
            warm=theta(j,:);
        end
    end
    [bestNLL,bestIndex]=min(nll); baseline=min(fit.nll,bestNLL);
    likelihoodRatio=2.*max(0,nll-baseline);
    critical=chiSquareOneCritical(options.profile_confidence);
    [ciLow,ciHigh,leftResolved,rightResolved]=connectedInterval( ...
        grid,likelihoodRatio,gammaHat,critical);
    details=fit.likelihood_details;
    guardActive=details.max_standardized_drift >= ...
        options.validity_fraction*options.max_standardized_drift;
    reliable=leftResolved && rightResolved && ~guardActive && ...
        fit.converged && details.trim_fraction<=options.max_trim_fraction;
    if bestNLL<fit.nll-options.improvement_tolerance
        status="invalid until unrestricted fit is polished";
        reliable=false;
    elseif guardActive
        status="unreliable: fit lies on Ait-Sahalia validity guard";
    elseif ~leftResolved || ~rightResolved
        status="unreliable: profile does not resolve confidence set";
    elseif gammaHat<=0.500001
        status="resolved one-sided interval at demographic boundary";
    elseif gammaHat>=0.999999
        status="resolved one-sided interval at environmental boundary";
    else
        status="resolved";
    end
    profile=emptyGammaProfile();
    profile.model_id=string(model.model_id);
    profile.gamma_hat=gammaHat;
    profile.ci_low=ciLow; profile.ci_high=ciHigh;
    profile.confidence=options.profile_confidence;
    profile.critical_LR=critical;
    profile.at_lower_bound=gammaHat<=0.500001;
    profile.at_upper_bound=gammaHat>=0.999999;
    profile.reliable=reliable; profile.status=status;
    profile.grid=grid; profile.nll=nll;
    profile.likelihood_ratio=likelihoodRatio;
    profile.parameters=theta; profile.exitflag=exitflag;
    profile.best_nll=bestNLL;
    profile.best_parameters=theta(bestIndex,:);
    profile.baseline_nll=baseline;
end

function [thetaBest,nllBest,exitBest]=fitAtFixedGamma( ...
        model,transitions,gammaValue,starts,fitOptions,options)
    gammaIndex=find(strcmp(model.parameter_names,'gamma'),1);
    lb=double(model.lower_bounds(:).'); ub=double(model.upper_bounds(:).');
    objective=@(theta) safeAitObjective(theta,model,transitions,fitOptions);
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
    runOrder=runOrder(1:min(options.profile_optimizer_starts,numel(runOrder)));
    if ~isempty(which('fmincon'))
        Aeq=zeros(1,numel(lb)); Aeq(gammaIndex)=1; beq=gammaValue;
        [Aineq,bineq]=hyperConstraint(model,options.ordering_gap);
        solverOptions=optimoptions('fmincon','Algorithm','sqp', ...
            'Display','off','MaxIterations',options.profile_max_iterations, ...
            'MaxFunctionEvaluations',options.profile_max_evaluations, ...
            'OptimalityTolerance',1e-7,'StepTolerance',1e-9, ...
            'FunctionTolerance',1e-7);
        for q=runOrder(:).'
            theta0=starts(q,:); theta0(gammaIndex)=gammaValue;
            try
                [theta,nll,exitflag]=fmincon(objective,theta0, ...
                    Aineq,bineq,Aeq,beq,lb,ub,[],solverOptions);
            catch
                theta=theta0; nll=fitOptions.penalty; exitflag=-99;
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
            fun=@(z) fixedGammaObjective(z,theta0,gammaIndex, ...
                gammaValue,free,lb,ub,transformOptions,objective);
            try
                [z,nll,exitflag]=fminsearch(fun,z0,solverOptions);
                theta=theta0;
                theta(free)=transformParameters(z,lb(free),ub(free), ...
                    'to_bounded',transformOptions);
                theta(gammaIndex)=gammaValue;
            catch
                theta=theta0; nll=fitOptions.penalty; exitflag=-99;
            end
            if isfinite(nll) && nll<nllBest
                thetaBest=theta; nllBest=nll; exitBest=exitflag;
            end
        end
    end
end

function value=fixedGammaObjective(z,theta,gammaIndex,gammaValue, ...
        free,lb,ub,transformOptions,objective)
    theta(free)=transformParameters(z,lb(free),ub(free), ...
        'to_bounded',transformOptions);
    theta(gammaIndex)=gammaValue;
    value=objective(theta);
end

function value=safeAitObjective(theta,model,transitions,fitOptions)
    try
        value=negLogLikAitSahalia(theta,transitions,model, ...
            fitOptions.ait_order,fitOptions);
        if ~isfinite(value) || ~isreal(value), value=fitOptions.penalty; end
    catch
        value=fitOptions.penalty;
    end
end

function [low,high,leftResolved,rightResolved]=connectedInterval( ...
        grid,likelihoodRatio,estimate,critical)
    [~,center]=min(abs(grid-estimate));
    if likelihoodRatio(center)>critical
        [~,center]=min(likelihoodRatio);
    end
    left=find(likelihoodRatio(1:center)>critical,1,'last');
    if isempty(left)
        low=grid(1); leftResolved=center==1;
    else
        low=linearCrossing(grid(left:left+1), ...
            likelihoodRatio(left:left+1),critical);
        leftResolved=true;
    end
    relative=find(likelihoodRatio(center+1:end)>critical,1,'first');
    if isempty(relative)
        high=grid(end); rightResolved=center==numel(grid);
    else
        right=center+relative;
        high=linearCrossing(grid(right-1:right), ...
            likelihoodRatio(right-1:right),critical);
        rightResolved=true;
    end
end

function value=linearCrossing(x,y,target)
    if abs(diff(y))<eps
        value=mean(x);
    else
        value=x(1)+(target-y(1))*diff(x)/diff(y);
    end
    value=max(min(value,max(x)),min(x));
end

% =========================================================================
% Summaries, matched A-versus-B comparison, and conclusion
% =========================================================================

function summary=summarizeFits(registry,fits,profiles,options)
    n=10;
    model_id=strings(n,1); model_name=strings(n,1);
    growth_type=strings(n,1); allee_type=strings(n,1);
    number_of_parameters=zeros(n,1); n_transitions=zeros(n,1);
    logLik=zeros(n,1); AIC=zeros(n,1); AICc=zeros(n,1); BIC=zeros(n,1);
    gamma=nan(n,1); gamma_CI_low=nan(n,1); gamma_CI_high=nan(n,1);
    gamma_profile_component_low=nan(n,1);
    gamma_profile_component_high=nan(n,1);
    gamma_profile_reliable=false(n,1); gamma_profile_status=strings(n,1);
    tau=nan(n,1); r=nan(n,1); c=nan(n,1); K=nan(n,1);
    strong_threshold=nan(n,1); weak_scale=nan(n,1);
    hyper_threshold_1=nan(n,1); hyper_threshold_2=nan(n,1);
    converged=false(n,1); bound_hit=false(n,1);
    bound_parameters=strings(n,1); max_standardized_drift=nan(n,1);
    trim_fraction=nan(n,1); validity_guard_active=false(n,1);
    optimizer_consistent=false(n,1); reported_fit_reliable=false(n,1);
    biological_region=strings(n,1); cooperation_present=false(n,1);
    parameters=strings(n,1);
    for q=1:n
        fit=fits{q}; model=registry(q); profile=profiles(q);
        model_id(q)=string(model.model_id); model_name(q)=string(model.model_name);
        growth_type(q)=string(model.growth_type);
        allee_type(q)=string(model.allee_type);
        number_of_parameters(q)=fit.k; n_transitions(q)=fit.n_transitions;
        logLik(q)=fit.logLik; AIC(q)=fit.AIC;
        AICc(q)=fit.AICc; BIC(q)=fit.BIC;
        gamma(q)=parameterValue(fit,'gamma');
        gamma_profile_component_low(q)=profile.ci_low;
        gamma_profile_component_high(q)=profile.ci_high;
        gamma_profile_reliable(q)=profile.reliable;
        gamma_profile_status(q)=profile.status;
        if profile.reliable
            gamma_CI_low(q)=profile.ci_low;
            gamma_CI_high(q)=profile.ci_high;
        end
        tau(q)=optionalParameter(fit,'tau'); r(q)=optionalParameter(fit,'r');
        c(q)=optionalParameter(fit,'c');
        strong_threshold(q)=optionalParameter(fit,'A');
        weak_scale(q)=optionalParameter(fit,'a');
        hyper_threshold_1(q)=optionalParameter(fit,'A1');
        hyper_threshold_2(q)=optionalParameter(fit,'A2');
        if isfinite(c(q)) && c(q)>0, K(q)=r(q)/c(q);
        elseif isfinite(c(q)), K(q)=Inf; end
        converged(q)=fit.converged; bound_hit(q)=fit.bound_hits.any;
        bound_parameters(q)=boundHitString(fit);
        details=fit.likelihood_details;
        max_standardized_drift(q)=details.max_standardized_drift;
        trim_fraction(q)=details.trim_fraction;
        validity_guard_active(q)=max_standardized_drift(q)>= ...
            options.validity_fraction*options.max_standardized_drift;
        optimizer_consistent(q)=fit.nll-profile.best_nll<= ...
            options.profile_gap_tolerance;
        reported_fit_reliable(q)=isReliable(fit,options) && ...
            optimizer_consistent(q);
        biological_region(q)=biologicalRegion(model,fit);
        cooperation_present(q)=hasCooperation(model,fit);
        parameters(q)=parameterString(fit.parameter_names,fit.parameters);
    end
    delta_AIC=AIC-min(AIC); delta_AICc=AICc-min(AICc);
    delta_BIC=BIC-min(BIC);
    AIC_weight=informationWeights(AIC);
    AICc_weight=informationWeights(AICc);
    BIC_weight=informationWeights(BIC);
    summary=table(model_id,model_name,growth_type,allee_type, ...
        number_of_parameters,n_transitions,logLik,AIC,AICc,BIC, ...
        delta_AIC,delta_AICc,delta_BIC,AIC_weight,AICc_weight,BIC_weight, ...
        gamma,gamma_CI_low,gamma_CI_high,gamma_profile_component_low, ...
        gamma_profile_component_high,gamma_profile_reliable, ...
        gamma_profile_status,tau,r,c,K,strong_threshold,weak_scale, ...
        hyper_threshold_1,hyper_threshold_2,converged,bound_hit, ...
        bound_parameters,max_standardized_drift,trim_fraction, ...
        validity_guard_active,optimizer_consistent,reported_fit_reliable, ...
        biological_region,cooperation_present,parameters);
    summary=sortrows(summary,'AICc');
    summary.rank_AICc=(1:n).';
    summary=movevars(summary,'rank_AICc','Before','model_id');
end

function comparison=buildMatchedComparison(subsetSummary,fullSummary)
    comparison=sortrows(subsetSummary,'model_id');
    full=sortrows(fullSummary,'model_id');
    assert(all(comparison.model_id==full.model_id));
    full_rank_AICc=full.rank_AICc;
    full_delta_AICc=full.delta_AICc;
    full_delta_BIC=full.delta_BIC;
    full_gamma=full.gamma;
    full_c=full.c; full_K=full.K;
    full_strong_threshold=full.strong_threshold;
    full_weak_scale=full.weak_scale;
    full_hyper_threshold_1=full.hyper_threshold_1;
    full_hyper_threshold_2=full.hyper_threshold_2;
    full_biological_region=full.biological_region;
    full_validity_guard_active=full.validity_guard_active;
    full_optimizer_consistent=full.optimizer_consistent;
    full_reported_fit_reliable=full.reported_fit_reliable;
    rank_change_subset_minus_full=comparison.rank_AICc-full_rank_AICc;
    comparison=addvars(comparison,full_rank_AICc,full_delta_AICc, ...
        full_delta_BIC,full_gamma,full_c,full_K,full_strong_threshold, ...
        full_weak_scale,full_hyper_threshold_1,full_hyper_threshold_2, ...
        full_biological_region,full_validity_guard_active, ...
        full_optimizer_consistent,full_reported_fit_reliable, ...
        rank_change_subset_minus_full,'After','parameters');
end

function conclusion=buildConclusion(subsetSummary,fullSummary,comparison)
    fullBest=sortrows(fullSummary,'AICc'); fullBest=fullBest(1,:);
    subsetBest=sortrows(subsetSummary,'AICc'); subsetBest=subsetBest(1,:);
    fullSupported=fullSummary.delta_AICc<=6 & ...
        fullSummary.reported_fit_reliable;
    subsetSupported=subsetSummary.delta_AICc<=6 & ...
        subsetSummary.reported_fit_reliable;
    fullCooperation=any(fullSupported & fullSummary.cooperation_present);
    subsetCooperation=any(subsetSupported & subsetSummary.cooperation_present);
    conclusion=struct();
    conclusion.analysis_role= ...
        "secondary sensitivity B; individual-transition Johnson subset";
    conclusion.comparison_rule= ...
        "compare rank, deltas, parameters, regions, and validity; not raw logLik/AIC";
    conclusion.full_best_model=fullBest.model_id;
    conclusion.subset_best_model=subsetBest.model_id;
    conclusion.selected_drift_changed= ...
        fullBest.model_id~=subsetBest.model_id;
    conclusion.full_best_gamma=fullBest.gamma;
    conclusion.subset_best_gamma=subsetBest.gamma;
    conclusion.gamma_shift=subsetBest.gamma-fullBest.gamma;
    conclusion.full_best_region=fullBest.biological_region;
    conclusion.subset_best_region=subsetBest.biological_region;
    conclusion.full_supported_cooperation=fullCooperation;
    conclusion.subset_supported_cooperation=subsetCooperation;
    conclusion.cooperation_conclusion_changed= ...
        fullCooperation~=subsetCooperation;
    conclusion.models_moving_into_support=comparison.model_id( ...
        comparison.delta_AICc<=6 & comparison.reported_fit_reliable & ...
        comparison.full_delta_AICc>6);
    conclusion.models_moving_out_of_support=comparison.model_id( ...
        comparison.full_delta_AICc<=6 & ...
        comparison.full_reported_fit_reliable & comparison.delta_AICc>6);
end

% =========================================================================
% Figures, artifact validation, and display
% =========================================================================

function files=makeFigures(summary,profiles,comparison,folder)
    files=strings(0,1);
    ids=summary.model_id;

    f=figure('Visible','off','Color','w','Position',[100 100 1100 620]);
    tiledlayout(2,1,'Padding','compact','TileSpacing','compact');
    nexttile;
    b=bar(categorical(ids,ids),summary.delta_AICc,'FaceColor','flat');
    b.CData=repmat([0.20 0.48 0.75],height(summary),1);
    b.CData(~summary.reported_fit_reliable,:)=repmat([0.82 0.32 0.25], ...
        nnz(~summary.reported_fit_reliable),1);
    ylabel('\Delta AICc');
    title('Johnson subset: free-\gamma AICc ranking'); grid on;
    nexttile;
    b=bar(categorical(ids,ids),summary.delta_BIC,'FaceColor','flat');
    b.CData=repmat([0.28 0.62 0.42],height(summary),1);
    b.CData(~summary.reported_fit_reliable,:)=repmat([0.82 0.32 0.25], ...
        nnz(~summary.reported_fit_reliable),1);
    ylabel('\Delta BIC'); xlabel('Model (subset AICc order)'); grid on;
    files=saveFigurePair(f,folder,'johnson_subset_information_criteria',files);

    ordered=compose("M%02d",(1:10).');
    f=figure('Visible','off','Color','w','Position',[80 80 1250 760]);
    layout=tiledlayout(2,5,'Padding','compact','TileSpacing','compact');
    for q=1:10
        p=profiles(strcmp(string({profiles.model_id}),ordered(q)));
        nexttile; hold on;
        finite=isfinite(p.likelihood_ratio) & p.likelihood_ratio<25;
        plot(p.grid(finite),p.likelihood_ratio(finite),'-o', ...
            'LineWidth',1.2,'MarkerSize',3,'Color',[0.1 0.35 0.7]);
        yline(p.critical_LR,'--','95%','Color',[0.75 0.2 0.2]);
        xline(p.gamma_hat,':','Color',[0.15 0.15 0.15]);
        upper=max([5;p.likelihood_ratio(finite)]);
        xlim([0.5 1]); ylim([0 max(5,min(25,upper))]);
        title(sprintf('%s: %.3f',ordered(q),p.gamma_hat)); grid on;
        if q>5, xlabel('\gamma'); end
        if q==1 || q==6, ylabel('Profile LR'); end
    end
    title(layout,'Johnson-subset free-\gamma profile likelihoods');
    files=saveFigurePair(f,folder,'johnson_subset_gamma_profiles',files);

    byID=sortrows(summary,'model_id');
    f=figure('Visible','off','Color','w','Position',[120 120 1050 520]);
    hold on; y=1:10;
    low=byID.gamma-byID.gamma_CI_low;
    high=byID.gamma_CI_high-byID.gamma;
    for q=1:10
        color=[0.15 0.55 0.30];
        if ~byID.gamma_profile_reliable(q), color=[0.80 0.35 0.20]; end
        if byID.gamma_profile_reliable(q)
            errorbar(byID.gamma(q),y(q),low(q),high(q),'horizontal','o', ...
                'Color',color,'MarkerFaceColor',color,'LineWidth',1.3);
        else
            plot(byID.gamma(q),y(q),'o','Color',color, ...
                'MarkerFaceColor',color,'LineWidth',1.3);
        end
    end
    xline(0.5,'--','demographic'); xline(1,'--','environmental');
    xlim([0.48 1.02]); ylim([0.5 10.5]);
    yticks(y); yticklabels(byID.model_id); set(gca,'YDir','reverse');
    xlabel('\gamma (interval shown only for reliable profiles)');
    ylabel('Model'); title('Johnson-subset noise exponents'); grid on;
    files=saveFigurePair(f,folder,'johnson_subset_gamma_intervals',files);

    comparison=sortrows(comparison,'model_id');
    f=figure('Visible','off','Color','w','Position',[70 70 1350 470]);
    layout=tiledlayout(1,3,'Padding','compact','TileSpacing','compact');
    nexttile; hold on;
    scatter(comparison.full_rank_AICc,comparison.rank_AICc,55,'filled');
    plot([1 10],[1 10],'k--');
    for q=1:height(comparison)
        text(comparison.full_rank_AICc(q)+0.1,comparison.rank_AICc(q), ...
            comparison.model_id(q),'FontSize',8);
    end
    xlim([0.5 10.5]); ylim([0.5 10.5]);
    set(gca,'XDir','reverse','YDir','reverse');
    xlabel('Full-data rank'); ylabel('Subset rank');
    title('AICc rank'); grid on;

    nexttile; hold on;
    y=1:height(comparison);
    hShift=plot(nan,nan,'-','Color',[0.55 0.55 0.55], ...
        'LineWidth',1.1);
    for q=1:height(comparison)
        plot([comparison.full_gamma(q),comparison.gamma(q)],[y(q),y(q)], ...
            '-','Color',[0.55 0.55 0.55],'LineWidth',1.1, ...
            'HandleVisibility','off');
    end
    hFull=scatter(comparison.full_gamma,y,45,[0.10 0.42 0.75],'filled');
    hSubset=scatter(comparison.gamma,y,45,[0.88 0.36 0.12],'filled');
    xline(0.5,'k--'); xline(1,'k--');
    xlim([0.48 1.02]); ylim([0.5 10.5]);
    yticks(y); yticklabels(comparison.model_id); set(gca,'YDir','reverse');
    xlabel('\gamma'); ylabel('Model'); title('Noise-exponent shift');
    legend([hShift,hFull,hSubset], ...
        {'Model-wise shift','Full data','Johnson subset'}, ...
        'Location','southeast'); grid on;

    nexttile;
    values=[log10(1+comparison.full_delta_AICc), ...
        log10(1+comparison.delta_AICc)];
    bar(categorical(comparison.model_id,comparison.model_id),values);
    ylabel('log_{10}(1+\Delta AICc)'); xlabel('Model');
    title('Relative support within each dataset');
    legend({'Full data','Johnson subset'},'Location','northwest'); grid on;
    title(layout,'Matched dataset-effect comparison (no raw IC comparison)');
    files=saveFigurePair(f,folder,'full_vs_johnson_subset_comparison',files);
end

function files=saveFigurePair(f,folder,stem,files)
    png=fullfile(folder,[stem '.png']);
    pdf=fullfile(folder,[stem '.pdf']);
    exportgraphics(f,png,'Resolution',220);
    exportgraphics(f,pdf,'ContentType','vector');
    close(f); files=[files;string(png);string(pdf)];
end

function validateFinalArtifacts(matFile,csvFile,figureFiles,summary, ...
        comparison,fits,profiles,transitions,audit)
    assert(isfile(matFile) && isfile(csvFile));
    assert(height(summary)==10 && numel(unique(summary.model_id))==10);
    assert(all(sort(summary.model_id)==compose("M%02d",(1:10).')));
    assert(all(summary.n_transitions==9858));
    assert(numel(transitions.x_from)==9890);
    assert(sum(audit.n_wells)==114);
    assert(sum(audit.n_transitions_total)==9890);
    assert(sum(audit.n_positive_endpoints)==9858);
    assert(all(cellfun(@(f) ~isempty(f) && isfinite(f.nll),fits)));
    assert(all(arrayfun(@profileComplete,profiles)));
    assert(abs(sum(summary.AIC_weight)-1)<1e-10);
    assert(abs(sum(summary.AICc_weight)-1)<1e-10);
    assert(abs(sum(summary.BIC_weight)-1)<1e-10);
    assert(height(comparison)==10 && all(isfile(figureFiles)));
    csv=readtable(csvFile,'TextType','string');
    assert(height(csv)==10 && all(csv.model_id==comparison.model_id));
    assert(all(ismember({'full_rank_AICc','full_delta_AICc', ...
        'full_delta_BIC','full_gamma','full_c', ...
        'full_biological_region','full_reported_fit_reliable'}, ...
        csv.Properties.VariableNames)));
end

function displaySummary(summary,comparison,conclusion)
    fprintf('\n=== Johnson-subset AICc ranking ===\n');
    disp(summary(:,{'rank_AICc','model_id','AICc','delta_AICc', ...
        'delta_BIC','gamma','gamma_CI_low','gamma_CI_high', ...
        'reported_fit_reliable','biological_region'}));
    fprintf('\n=== Matched full-data versus subset comparison ===\n');
    disp(comparison(:,{'model_id','full_rank_AICc','rank_AICc', ...
        'full_delta_AICc','delta_AICc','full_gamma','gamma', ...
        'full_biological_region','biological_region', ...
        'full_reported_fit_reliable','reported_fit_reliable'}));
    fprintf('\nFull best: %s; subset best: %s; gamma shift %.6g.\n', ...
        conclusion.full_best_model,conclusion.subset_best_model, ...
        conclusion.gamma_shift);
    fprintf('Selected drift changed=%d; cooperation conclusion changed=%d.\n', ...
        conclusion.selected_drift_changed, ...
        conclusion.cooperation_conclusion_changed);
end

function results=assembleResults(saved,matFile,csvFile,figureFiles)
    results=saved;
    results.mat_file=matFile; results.csv_file=csvFile;
    results.figure_files=figureFiles;
end

% =========================================================================
% Small utilities
% =========================================================================

function fit=findSavedFit(saved,id)
    index=find(strcmp({saved.reportedFits.model_id},char(id)),1);
    assert(~isempty(index),'Saved layer does not contain %s.',id);
    fit=saved.reportedFits(index);
end

function fit=findFullFit(fullData,id)
    index=find(string(fullData.modelIDs(:))==id,1);
    assert(~isempty(index) && ~isempty(fullData.fits{index}), ...
        'Completed Part 2 does not contain %s.',id);
    fit=fullData.fits{index};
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

function tf=isReliable(fit,options)
    details=fit.likelihood_details;
    failure="";
    if isfield(details,'failure_reason')
        failure=string(details.failure_reason);
    end
    tf=fit.converged && fit.nll<options.penalty && ...
        details.max_standardized_drift < ...
        options.validity_fraction*options.max_standardized_drift && ...
        details.trim_fraction<=options.max_trim_fraction && ...
        all(strlength(failure)==0);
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
            index=find(strcmp(model.parameter_names,'a'),1);
            tf=A>1e-6 || (abs(A)<=1e-6 && ...
                parameterValue(fit,'a')>model.lower_bounds(index)+1e-4);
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
        'ci_high',NaN,'confidence',NaN,'critical_LR',NaN, ...
        'at_lower_bound',false,'at_upper_bound',false, ...
        'reliable',false,'status',"",'grid',[],'nll',[], ...
        'likelihood_ratio',[],'parameters',[],'exitflag',[], ...
        'best_nll',Inf,'best_parameters',[],'baseline_nll',Inf);
end

function text=formatNumber(value)
    if isfinite(value)
        text=sprintf('%.7g',value);
    elseif isinf(value) && value>0
        text='Inf';
    else
        text='NaN';
    end
end
