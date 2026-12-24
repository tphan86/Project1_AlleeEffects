function results = run_fullgrid_sensitivity(userOptions)
%RUN_FULLGRID_SENSITIVITY Full ten-model free-gamma sensitivity analysis.
%
%   RESULTS = RUN_FULLGRID_SENSITIVITY()
%   RESULTS = RUN_FULLGRID_SENSITIVITY(USEROPTIONS)
%
% Prompt 10, Part 2. Fit M01--M10 with gamma in [1/2,1] to the full
% 357-well BT-474 dataset using the individual-transition, positive-state,
% order-2 Ait-Sahalia likelihood. Protocol-matched free-gamma fits and gamma
% profiles already executed in Prompt 9 are reused with explicit provenance;
% missing models and profiles are computed here. The MAT output doubles as a
% recoverable checkpoint and is marked complete only after every fit/profile,
% CSV, and figure has been validated.
%
% Authorized outputs:
%   outputs/fullgrid_full_transition_summary.mat
%   outputs/fullgrid_full_transition_summary.csv
%   figures/uncertainty/fullgrid_full/*.png, *.pdf

    if nargin<1 || isempty(userOptions), userOptions=struct(); end
    options=defaults(userOptions);

    thisDir=fileparts(mfilename('fullpath'));
    phase2Root=fullfile(thisDir,'..','..');
    modelDir=fullfile(phase2Root,'code','models');
    likelihoodDir=fullfile(phase2Root,'code','likelihood');
    addpath(modelDir);
    addpath(likelihoodDir);

    processedFile=fullfile(phase2Root,'data','processed','bt474_clean.mat');
    layer1File=fullfile(phase2Root,'outputs','layer1_fit_summary.mat');
    layer2File=fullfile(phase2Root,'outputs','layer2_fit_summary.mat');
    layer3File=fullfile(phase2Root,'outputs','layer3_gamma_summary.mat');
    outputFile=fullfile(phase2Root,'outputs', ...
        'fullgrid_full_transition_summary.mat');
    csvFile=fullfile(phase2Root,'outputs', ...
        'fullgrid_full_transition_summary.csv');
    figureDir=fullfile(phase2Root,'figures','uncertainty','fullgrid_full');
    assert(all(isfile({processedFile,layer1File,layer2File,layer3File})), ...
        'run_fullgrid_sensitivity:missingInputs', ...
        'Completed Prompt 2 and Layer 1--3 archives are required.');
    if ~isfolder(figureDir), mkdir(figureDir); end

    if options.reuse_saved_results && isfile(outputFile)
        saved=load(outputFile);
        if isfield(saved,'analysisStatus')
            savedStatus=saved.analysisStatus;
        elseif isfield(saved,'analysis_status')
            savedStatus=saved.analysis_status;
        else
            savedStatus=[];
        end
        assert(~isempty(savedStatus) && savedStatus.complete, ...
            'run_fullgrid_sensitivity:incompleteSaved', ...
            'The saved Part-2 archive is an incomplete checkpoint.');
        figureFiles=makeFigures(saved.summary,saved.gammaProfiles,figureDir);
        results=assembleResults(saved,outputFile,csvFile,figureFiles);
        fprintf('Regenerated %d full-grid figure files from saved results.\n', ...
            numel(figureFiles));
        return
    end

    data=load(processedFile,'raw','transitions','diagnostics','meta');
    validateData(data);
    transitions=data.transitions;
    layer1=load(layer1File,'reportedFits','options','provenance');
    layer2=load(layer2File,'reportedFits','options','provenance');
    layer3=load(layer3File,'freeFits','robustnessIDs','primaryIDs', ...
        'gammaProfiles','options','provenance','gammaSelection');
    registry=getModelRegistry('layer3','c');
    modelIDs=string({registry.model_id}).';
    assert(isequal(modelIDs,compose("M%02d",(1:10).')));

    [fits,gammaProfiles,reusedIDs,analysisStatus]=initializeState( ...
        outputFile,registry,modelIDs,layer3,options);
    provenance=makeProvenance(data,processedFile,layer1File,layer2File, ...
        layer3File,reusedIDs,options);
    saveCheckpoint(outputFile,registry,modelIDs,fits,gammaProfiles, ...
        options,provenance,analysisStatus);

    fprintf('\n============================================================\n');
    fprintf('PROMPT 10 PART 2: full ten-model free-gamma grid\n');
    fprintf('357 wells, N0=1,...,18; 30,447 total transitions\n');
    fprintf('30,404 common positive-endpoint transitions\n');
    fprintf('Reused Prompt-9 fits: %s\n',strjoin(cellstr(reusedIDs),', '));
    fprintf('New free-gamma fits required: %s\n', ...
        strjoin(cellstr(modelIDs(cellfun(@isempty,fits))),', '));
    fprintf('============================================================\n');

    fitOptions=commonFitOptions(options);
    for q=1:numel(modelIDs)
        if ~isempty(fits{q}), continue; end
        id=modelIDs(q); model=registry(q);
        fixed1=findSavedFit(layer1,id);
        fixedHalf=findSavedFit(layer2,id);
        starts=buildFreeStarts(model,fixed1,fixedHalf, ...
            options.gamma_preview,options.free_n_starts,options.seed+100*q);
        starts=addCrossModelStarts(starts,model,id,fits,modelIDs,registry);
        starts=expandStarts(starts,model,options.free_n_starts, ...
            options.seed+100*q);
        localOptions=fitOptions;
        localOptions.seed=options.seed+100*q;
        fprintf(['\nNew free-gamma fit %s (%d parameters, %d screened ', ...
            'starts; %d-basin polish) ...\n'], ...
            id,model.number_of_parameters,size(starts,1), ...
            options.polish_n_starts);
        fit=stagedFitOneModel(model,transitions,starts,localOptions,options);
        fits{q}=fit;
        analysisStatus.fit_complete(q)=true;
        analysisStatus.last_completed="fit "+id;
        analysisStatus.updated=datetime('now','TimeZone','local');
        saveCheckpoint(outputFile,registry,modelIDs,fits,gammaProfiles, ...
            options,provenance,analysisStatus);
        fprintf('  NLL %.8f; gamma %.8f; reliable=%d; %s\n', ...
            fit.nll,parameterValue(fit,'gamma'),isReliable(fit,options), ...
            biologicalRegion(model,fit));
    end

    % Profile gamma for every model. Five primary profiles are reused from
    % Prompt 9; all other profiles are computed under the same likelihood.
    for q=1:numel(modelIDs)
        id=modelIDs(q); model=registry(q); fit=fits{q};
        existingComplete=profileComplete(gammaProfiles(q));
        if existingComplete && ( ...
                fit.nll-gammaProfiles(q).best_nll<=options.profile_gap_tolerance || ...
                ~options.reconcile_profiles)
            continue
        end
        fixed1=findSavedFit(layer1,id);
        fixedHalf=findSavedFit(layer2,id);
        baseStarts=buildFreeStarts(model,fixed1,fixedHalf, ...
            options.gamma_preview,options.profile_start_count, ...
            options.seed+500+q);
        baseStarts=addCrossModelStarts(baseStarts,model,id, ...
            fits,modelIDs,registry);
        if existingComplete
            profile=gammaProfiles(q);
            fprintf('\nReconciling %s: profile improves NLL by %.6g ...\n', ...
                id,fit.nll-profile.best_nll);
        else
            fprintf('\nProfiling gamma for %s ...\n',id);
            profile=profileGamma(model,fit,transitions,fitOptions, ...
                options,baseStarts);
        end

        % A profile can expose a missed unrestricted optimum. Promote its
        % best constrained point to an unrestricted start and iterate until
        % the saved fit and profile agree or the prespecified round limit is
        % reached. Reliability remains false when a residual gap survives.
        round=0;
        while profile.best_nll<fit.nll-options.profile_gap_tolerance && ...
                round<options.max_profile_polish_rounds
            round=round+1;
            fprintf(['  Profile reconciliation %d/%d: NLL gap %.6g ', ...
                'for %s ...\n'],round,options.max_profile_polish_rounds, ...
                fit.nll-profile.best_nll,id);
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
            options,provenance,analysisStatus);
        fprintf('  gamma %.7f; 95%% profile [%s, %s]; %s\n', ...
            profile.gamma_hat,formatNumber(profile.ci_low), ...
            formatNumber(profile.ci_high),profile.status);
    end

    summary=summarizeFits(registry,fits,gammaProfiles,options);
    newModelComparison=compareNewModels(summary);
    conclusion=buildConclusion(summary,newModelComparison,layer3);
    analysisStatus.complete=true;
    analysisStatus.last_completed="complete";
    analysisStatus.updated=datetime('now','TimeZone','local');
    provenance.completed=analysisStatus.updated;

    writetable(summary,csvFile);
    figureFiles=makeFigures(summary,gammaProfiles,figureDir);
    save(outputFile,'registry','modelIDs','fits','gammaProfiles','summary', ...
        'newModelComparison','conclusion','options','provenance', ...
        'analysisStatus','figureFiles','-v7.3');
    validateFinalArtifacts(outputFile,csvFile,figureFiles,summary, ...
        fits,gammaProfiles,transitions);

    saved=load(outputFile);
    results=assembleResults(saved,outputFile,csvFile,figureFiles);
    displaySummary(summary,newModelComparison,conclusion);
    fprintf('Saved %s\nSaved %s\n',outputFile,csvFile);
end

% =========================================================================
% State, validation, and provenance
% =========================================================================

function options=defaults(user)
    options=struct( ...
        'seed',20260802, ...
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
        'reconcile_profiles',true, ...
        'reuse_prompt9_fits',true, ...
        'reuse_prompt9_profiles',true, ...
        'reuse_saved_results',false);
    names=fieldnames(user);
    for q=1:numel(names), options.(names{q})=user.(names{q}); end
    validateattributes(options.profile_points,{'numeric'}, ...
        {'scalar','integer','>=',7});
    validateattributes(options.profile_confidence,{'numeric'}, ...
        {'scalar','>',0,'<',1});
end

function validateData(data)
    assert(data.raw.n_selected==357);
    assert(isequal(double(data.raw.N0_list(:).'),1:18));
    assert(numel(data.transitions.x_from)==30447);
    assert(all(abs(data.transitions.dt_hours-4)<1e-10));
    assert(nnz(data.transitions.x_from>0 & data.transitions.x_to>0)==30404);
end

function [fits,profiles,reusedIDs,status]=initializeState( ...
        outputFile,registry,modelIDs,layer3,options)
    fits=cell(10,1);
    profiles=repmat(emptyGammaProfile(),10,1);
    reusedIDs=strings(0,1);
    status=struct('complete',false,'fit_complete',false(10,1), ...
        'profile_complete',false(10,1),'last_completed',"initialized", ...
        'updated',datetime('now','TimeZone','local'));

    if options.resume_checkpoint && isfile(outputFile)
        saved=load(outputFile);
        if isfield(saved,'analysisStatus')
            savedStatus=saved.analysisStatus;
        elseif isfield(saved,'analysis_status')
            savedStatus=saved.analysis_status;
        else
            savedStatus=[];
        end
        if ~isempty(savedStatus) && isfield(saved,'modelIDs') && ...
                isequal(string(saved.modelIDs(:)),modelIDs)
            if isfield(saved,'fits'), fits=saved.fits; end
            if isfield(saved,'gammaProfiles'), profiles=saved.gammaProfiles; end
            status=savedStatus;
            fprintf('Resuming Part-2 checkpoint: %s.\n',status.last_completed);
            reusedIDs=modelIDs(~cellfun(@isempty,fits));
            return
        end
    end

    if options.reuse_prompt9_fits
        sourceIDs=string(layer3.robustnessIDs(:));
        assert(numel(sourceIDs)==numel(layer3.freeFits));
        for q=1:numel(sourceIDs)
            target=find(modelIDs==sourceIDs(q),1);
            fit=layer3.freeFits{q};
            assert(strcmp(fit.model_id,registry(target).model_id));
            assert(strcmp(fit.gamma_mode,'estimated'));
            assert(fit.approximation_order==options.ait_order);
            assert(strcmp(fit.zero_policy,options.zero_policy));
            assert(fit.n_transitions==30404);
            fits{target}=fit;
            status.fit_complete(target)=true;
        end
        reusedIDs=sourceIDs;
    end
    if options.reuse_prompt9_profiles
        sourceIDs=string({layer3.gammaProfiles.model_id}).';
        for q=1:numel(sourceIDs)
            target=find(modelIDs==sourceIDs(q),1);
            profiles(target)=layer3.gammaProfiles(q);
            status.profile_complete(target)=true;
        end
    end
end

function provenance=makeProvenance(data,processedFile,layer1File, ...
        layer2File,layer3File,reusedIDs,options)
    provenance=struct();
    provenance.created=datetime('now','TimeZone','local');
    provenance.driver=mfilename;
    provenance.analysis_role= ...
        'secondary full-grid sensitivity; does not replace Prompt 9 primary';
    provenance.processed_file=processedFile;
    provenance.processed_source=data.meta.source_file;
    provenance.layer1_file=layer1File;
    provenance.layer2_file=layer2File;
    provenance.layer3_file=layer3File;
    provenance.reused_prompt9_fit_ids=reusedIDs;
    provenance.new_fit_ids=setdiff(compose("M%02d",(1:10).'), ...
        reusedIDs,'stable');
    provenance.n_wells=data.raw.n_selected;
    provenance.N0=data.raw.N0_list;
    provenance.n_transitions_total=numel(data.transitions.x_from);
    provenance.n_transitions_positive=nnz( ...
        data.transitions.x_from>0 & data.transitions.x_to>0);
    provenance.n_excluded_nonpositive= ...
        provenance.n_transitions_total-provenance.n_transitions_positive;
    provenance.reported_likelihood=sprintf( ...
        'Ait-Sahalia order %d positive-state expansion',options.ait_order);
    provenance.matlab_version=version;
    provenance.matlab_release=version('-release');
    provenance.optimization_toolbox_available=~isempty(which('fmincon'));
    provenance.symbolic_toolbox_available=~isempty(which('sym'));
end

function saveCheckpoint(file,registry,modelIDs,fits,gammaProfiles, ...
        options,provenance,analysisStatus)
    save(file,'registry','modelIDs','fits','gammaProfiles','options', ...
        'provenance','analysisStatus','-v7.3');
end

% =========================================================================
% Starts and fitting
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
% Give every prespecified start a bounded screening budget, then spend the
% strict optimization budget only on the best distinct basins. This retains
% twelve-start coverage without allowing obviously poor basins to consume
% the entire run.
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
    if polish.nll<=screen.nll
        fit=polish;
    else
        fit=screen;
    end
    fit.staged_fitting=true;
    fit.staged_n_starts_total=size(starts,1);
    fit.staged_polish_starts=size(candidates,1);
    fit.screening_best_nll=screen.nll;
    fit.polishing_best_nll=polish.nll;
    fit.screening_all_nll=screen.all_nll;
    fit.screening_all_exitflags=screen.all_exitflags;
end

function starts=buildFreeStarts(model,fixed1,fixedHalf,gammaPreview, ...
        targetCount,seed)
    starts=[mapFixedFit(fixedHalf,model,0.5); ...
        mapFixedFit(fixed1,model,1);model.default_initial_guess];
    meanStart=0.5.*(starts(1,:)+starts(2,:));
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

function starts=addCrossModelStarts(starts,model,id,fits,ids,registry)
    candidates=strings(0,1);
    switch char(id)
        case 'M03', candidates="M01";
        case 'M06', candidates="M10";
        case 'M07', candidates=["M03";"M02"];
    end
    for q=1:numel(candidates)
        index=find(ids==candidates(q),1);
        if isempty(index) || isempty(fits{index}), continue; end
        starts(end+1,:)=mapAcrossModels(fits{index},registry(index),model); %#ok<AGROW>
    end
end

function theta=mapAcrossModels(sourceFit,~,targetModel)
    theta=targetModel.default_initial_guess;
    for q=1:numel(targetModel.parameter_names)
        name=targetModel.parameter_names{q};
        source=find(strcmp(sourceFit.parameter_names,name),1);
        if ~isempty(source), theta(q)=sourceFit.parameters(source); end
    end
    if any(strcmp(targetModel.parameter_names,'A')) && ...
            ~any(strcmp(sourceFit.parameter_names,'A'))
        theta(strcmp(targetModel.parameter_names,'A'))=0;
    end
    if any(strcmp(targetModel.parameter_names,'c')) && ...
            ~any(strcmp(sourceFit.parameter_names,'c'))
        theta(strcmp(targetModel.parameter_names,'c'))=0;
    end
    theta=min(max(theta,targetModel.lower_bounds),targetModel.upper_bounds);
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
        if isfinite(nll(j)) && nll(j)<fitOptions.penalty, warm=theta(j,:); end
    end
    [bestNLL,bestIndex]=min(nll); baseline=min(fit.nll,bestNLL);
    LR=2.*max(0,nll-baseline);
    critical=chiSquareOneCritical(options.profile_confidence);
    [ciLow,ciHigh,leftResolved,rightResolved]=connectedInterval( ...
        grid,LR,gammaHat,critical);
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
    profile.grid=grid; profile.nll=nll; profile.likelihood_ratio=LR;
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
        grid,LR,estimate,critical)
    [~,center]=min(abs(grid-estimate));
    if LR(center)>critical, [~,center]=min(LR); end
    left=find(LR(1:center)>critical,1,'last');
    if isempty(left)
        low=grid(1); leftResolved=center==1;
    else
        low=linearCrossing(grid(left:left+1),LR(left:left+1),critical);
        leftResolved=true;
    end
    relative=find(LR(center+1:end)>critical,1,'first');
    if isempty(relative)
        high=grid(end); rightResolved=center==numel(grid);
    else
        right=center+relative;
        high=linearCrossing(grid(right-1:right),LR(right-1:right),critical);
        rightResolved=true;
    end
end

function value=linearCrossing(x,y,target)
    if abs(diff(y))<eps, value=mean(x);
    else, value=x(1)+(target-y(1))*diff(x)/diff(y);
    end
    value=max(min(value,max(x)),min(x));
end

% =========================================================================
% Summaries and conclusions
% =========================================================================

function summary=summarizeFits(registry,fits,profiles,options)
    n=10;
    model_id=strings(n,1); model_name=strings(n,1);
    growth_type=strings(n,1); allee_type=strings(n,1);
    number_of_parameters=zeros(n,1);
    n_transitions=zeros(n,1); logLik=zeros(n,1);
    AIC=zeros(n,1); AICc=zeros(n,1); BIC=zeros(n,1);
    gamma=nan(n,1); gamma_CI_low=nan(n,1); gamma_CI_high=nan(n,1);
    gamma_profile_component_low=nan(n,1);
    gamma_profile_component_high=nan(n,1);
    gamma_profile_reliable=false(n,1); gamma_profile_status=strings(n,1);
    tau=nan(n,1); r=nan(n,1); c=nan(n,1); K=nan(n,1);
    strong_threshold=nan(n,1); weak_scale=nan(n,1);
    hyper_threshold_1=nan(n,1); hyper_threshold_2=nan(n,1);
    converged=false(n,1); bound_hit=false(n,1); bound_parameters=strings(n,1);
    max_standardized_drift=nan(n,1); trim_fraction=nan(n,1);
    validity_guard_active=false(n,1); optimizer_consistent=false(n,1);
    reported_fit_reliable=false(n,1);
    biological_region=strings(n,1); cooperation_present=false(n,1);
    parameters=strings(n,1);
    for q=1:n
        fit=fits{q}; model=registry(q); profile=profiles(q);
        model_id(q)=string(model.model_id); model_name(q)=string(model.model_name);
        growth_type(q)=string(model.growth_type); allee_type(q)=string(model.allee_type);
        number_of_parameters(q)=fit.k; n_transitions(q)=fit.n_transitions;
        logLik(q)=fit.logLik; AIC(q)=fit.AIC; AICc(q)=fit.AICc; BIC(q)=fit.BIC;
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
    delta_AIC=AIC-min(AIC); delta_AICc=AICc-min(AICc); delta_BIC=BIC-min(BIC);
    AIC_weight=informationWeights(AIC); AICc_weight=informationWeights(AICc);
    BIC_weight=informationWeights(BIC);
    summary=table(model_id,model_name,growth_type,allee_type, ...
        number_of_parameters,n_transitions, ...
        logLik,AIC,AICc,BIC,delta_AIC,delta_AICc,delta_BIC,AIC_weight, ...
        AICc_weight,BIC_weight,gamma,gamma_CI_low,gamma_CI_high, ...
        gamma_profile_component_low,gamma_profile_component_high, ...
        gamma_profile_reliable,gamma_profile_status,tau,r,c,K, ...
        strong_threshold,weak_scale,hyper_threshold_1,hyper_threshold_2, ...
        converged,bound_hit,bound_parameters,max_standardized_drift, ...
        trim_fraction,validity_guard_active,optimizer_consistent, ...
        reported_fit_reliable, ...
        biological_region,cooperation_present,parameters);
    summary=sortrows(summary,'AICc');
    summary.rank_AICc=(1:n).';
    summary=movevars(summary,'rank_AICc','Before','model_id');
end

function comparison=compareNewModels(summary)
    newIDs=["M03";"M06";"M07"];
    comparison=summary(ismember(summary.model_id,newIDs), ...
        {'model_id','rank_AICc','delta_AICc','delta_BIC','gamma', ...
        'gamma_CI_low','gamma_CI_high','gamma_profile_component_low', ...
        'gamma_profile_component_high','gamma_profile_reliable', ...
        'reported_fit_reliable','biological_region','cooperation_present', ...
        'validity_guard_active','optimizer_consistent','bound_parameters'});
    comparison=sortrows(comparison,'rank_AICc');
end

function conclusion=buildConclusion(summary,newComparison,layer3)
    formal=summary(1,:);
    reliable=summary.reported_fit_reliable & summary.gamma_profile_reliable;
    if any(reliable)
        reliableRows=sortrows(summary(reliable,:),'AICc');
        bestReliable=reliableRows(1,:);
    else
        bestReliable=formal;
    end
    newCompetitive=newComparison.delta_AICc<=6;
    newReliable=newComparison.reported_fit_reliable & ...
        newComparison.gamma_profile_reliable;
    changedByNew=any(newCompetitive & newReliable);

    strongIDs=["M03";"M07"];
    strongRows=summary(ismember(summary.model_id,strongIDs),:);
    strongSupported=false;
    for q=1:height(strongRows)
        if strongRows.model_id(q)=="M03", nullID="M01"; else, nullID="M02"; end
        null=summary(summary.model_id==nullID,:);
        strongSupported=strongSupported || ( ...
            strongRows.reported_fit_reliable(q) && ...
            strongRows.gamma_profile_reliable(q) && ...
            strongRows.cooperation_present(q) && ...
            strongRows.AICc(q)<=null.AICc-6);
    end

    conclusion=struct();
    conclusion.analysis_role= ...
        "secondary sensitivity; Prompt 9 remains prespecified primary";
    conclusion.formal_best_model=formal.model_id;
    conclusion.formal_best_gamma=formal.gamma;
    conclusion.formal_best_region=formal.biological_region;
    conclusion.best_jointly_reliable_model=bestReliable.model_id;
    conclusion.best_jointly_reliable_gamma=bestReliable.gamma;
    conclusion.new_models_competitive_and_reliable=changedByNew;
    conclusion.strong_cooperation_supported=strongSupported;
    conclusion.prompt9_gamma=layer3.gammaSelection.gamma_hat;
    if changedByNew
        conclusion.noise_statement= ...
            "At least one newly added drift is competitive and reliable; the Prompt-9 noise conclusion requires sensitivity qualification.";
    else
        conclusion.noise_statement= ...
            "M03, M06, and M07 do not provide a competitive reliable counterexample to the Prompt-9 noise conclusion.";
    end
    if strongSupported
        conclusion.cooperation_statement= ...
            "A newly added positive-threshold model meets the prespecified reliability and Delta-AICc rule; cooperation sensitivity changes.";
    else
        conclusion.cooperation_statement= ...
            "The full grid does not make positive-threshold cooperation required under the prespecified rule.";
    end
end

% =========================================================================
% Figures, artifact checks, and display
% =========================================================================

function files=makeFigures(summary,profiles,folder)
    files=strings(0,1);
    ids=summary.model_id;

    f=figure('Visible','off','Color','w','Position',[100 100 1100 620]);
    tiledlayout(2,1,'Padding','compact','TileSpacing','compact');
    nexttile;
    b=bar(categorical(ids,ids),summary.delta_AICc,'FaceColor','flat');
    b.CData=repmat([0.20 0.48 0.75],height(summary),1);
    b.CData(summary.validity_guard_active,:) = repmat([0.82 0.32 0.25], ...
        nnz(summary.validity_guard_active),1);
    ylabel('\Delta AICc'); title('Full free-\gamma grid: AICc ranking'); grid on;
    nexttile;
    b=bar(categorical(ids,ids),summary.delta_BIC,'FaceColor','flat');
    b.CData=repmat([0.28 0.62 0.42],height(summary),1);
    b.CData(summary.validity_guard_active,:) = repmat([0.82 0.32 0.25], ...
        nnz(summary.validity_guard_active),1);
    ylabel('\Delta BIC'); xlabel('Model (AICc order)'); grid on;
    files=saveFigurePair(f,folder,'fullgrid_information_criteria',files);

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
        xlim([0.5 1]); ylim([0 max(5,min(25,max([5;p.likelihood_ratio(finite)])))]);
        title(sprintf('%s: %.3f',ordered(q),p.gamma_hat)); grid on;
        if q>5, xlabel('\gamma'); end
        if q==1 || q==6, ylabel('Profile LR'); end
    end
    title(layout,'Free-\gamma profile likelihoods for all ten drifts');
    files=saveFigurePair(f,folder,'fullgrid_gamma_profiles',files);

    byID=sortrows(summary,'model_id');
    f=figure('Visible','off','Color','w','Position',[120 120 1050 520]);
    hold on;
    y=1:10;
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
    xlabel('\gamma (interval shown only when the profile is reliable)');
    ylabel('Model');
    title('Noise-exponent sensitivity across the full drift grid'); grid on;
    files=saveFigurePair(f,folder,'fullgrid_gamma_intervals',files);
end

function files=saveFigurePair(f,folder,stem,files)
    png=fullfile(folder,[stem '.png']); pdf=fullfile(folder,[stem '.pdf']);
    exportgraphics(f,png,'Resolution',220);
    exportgraphics(f,pdf,'ContentType','vector');
    close(f); files=[files;string(png);string(pdf)];
end

function validateFinalArtifacts(matFile,csvFile,figureFiles,summary, ...
        fits,profiles,transitions)
    assert(isfile(matFile) && isfile(csvFile));
    assert(height(summary)==10 && numel(unique(summary.model_id))==10);
    assert(all(sort(summary.model_id)==compose("M%02d",(1:10).')));
    assert(all(summary.n_transitions==30404));
    assert(numel(transitions.x_from)==30447);
    assert(all(cellfun(@(f) ~isempty(f) && isfinite(f.nll),fits)));
    assert(all(arrayfun(@profileComplete,profiles)));
    assert(abs(sum(summary.AICc_weight)-1)<1e-10);
    assert(abs(sum(summary.BIC_weight)-1)<1e-10);
    assert(all(isfile(figureFiles)));
    csv=readtable(csvFile,'TextType','string');
    assert(height(csv)==10 && all(csv.model_id==summary.model_id));
end

function displaySummary(summary,newComparison,conclusion)
    fprintf('\n=== Full-grid AICc ranking ===\n');
    disp(summary(:,{'rank_AICc','model_id','logLik','AICc','delta_AICc', ...
        'BIC','delta_BIC','gamma','gamma_CI_low','gamma_CI_high', ...
        'reported_fit_reliable','gamma_profile_reliable', ...
        'biological_region'}));
    fprintf('\n=== Newly added models ===\n'); disp(newComparison);
    fprintf('\n%s\n%s\n',conclusion.noise_statement, ...
        conclusion.cooperation_statement);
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
    tf=fit.converged && fit.nll<options.penalty && ...
        details.max_standardized_drift < ...
        options.validity_fraction*options.max_standardized_drift && ...
        details.trim_fraction<=options.max_trim_fraction && ...
        isempty(details.failure_reason);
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
            if A>1e-6, region="positive strong threshold";
            elseif A<-1e-6, region="negative-A inverse low-density effect";
            else, region="A=0 weak-Allee submodel";
            end
        case 'hyper'
            region="exploratory two-threshold factor";
    end
end

function text=boundHitString(fit)
    hit=fit.bound_hits.lower | fit.bound_hits.upper;
    if any(hit), text=string(strjoin(fit.parameter_names(hit),','));
    else, text="none"; end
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
    if isfinite(value), text=sprintf('%.7g',value);
    elseif isinf(value) && value>0, text='Inf'; else, text='NaN'; end
end
