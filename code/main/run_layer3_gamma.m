function results = run_layer3_gamma(userOptions)
%RUN_LAYER3_GAMMA Estimate gamma in sigma(x)=tau*x^gamma.
%
%   RESULTS = RUN_LAYER3_GAMMA()
%   RESULTS = RUN_LAYER3_GAMMA(USEROPTIONS)
%
% Phase 2, Prompt 9. The primary drift set is the frozen union carried
% forward by Layers 1 and 2. Order-2 Ait-Sahalia likelihoods compare
% gamma=1/2, gamma=1, and gamma fitted in [1/2,1]. Gamma is profiled for
% every primary candidate. Weak-Allee benchmark models M04 and M08 are also
% refitted so the central cooperation-versus-no-cooperation conclusion is
% tested at both endpoints and at the common data-preferred gamma.
%
% Outputs:
%   outputs/layer3_gamma_summary.mat
%   outputs/layer3_gamma_summary.csv
%   figures/layer3/*.png
%   figures/layer3/*.pdf

    if nargin<1 || isempty(userOptions), userOptions=struct(); end
    options=layer3Defaults(userOptions);

    thisDir=fileparts(mfilename('fullpath'));
    phase2Root=fullfile(thisDir,'..','..');
    modelsDir=fullfile(phase2Root,'code','models');
    likelihoodDir=fullfile(phase2Root,'code','likelihood');
    processedFile=fullfile(phase2Root,'data','processed','bt474_clean.mat');
    outputDir=fullfile(phase2Root,'outputs');
    figureDir=fullfile(phase2Root,'figures','layer3');
    layer1File=fullfile(outputDir,'layer1_fit_summary.mat');
    layer2File=fullfile(outputDir,'layer2_fit_summary.mat');
    addpath(modelsDir);
    addpath(likelihoodDir);
    if ~isfolder(outputDir), mkdir(outputDir); end
    if ~isfolder(figureDir), mkdir(figureDir); end

    assert(isfile(layer1File) && isfile(layer2File), ...
        'run_layer3_gamma:fixedLayersRequired', ...
        'Completed Layer-1 and Layer-2 MAT archives are required.');
    data=load(processedFile,'raw','transitions','diagnostics','meta');
    assert(data.raw.n_selected==357);
    assert(isequal(double(data.raw.N0_list(:).'),1:18));
    assert(numel(data.transitions.x_from)==30447);
    assert(all(abs(data.transitions.dt_hours-4)<1e-10));
    transitions=data.transitions;
    diagnostic=extractNoiseDiagnostic(data.diagnostics);

    layer1=load(layer1File,'models','reportedFits','reportedSummary', ...
        'bestStructures','provenance');
    layer2=load(layer2File,'models','reportedFits','reportedSummary', ...
        'bestStructures','layer3Union','provenance');
    assert(isfield(layer2,'layer3Union'), ...
        'run_layer3_gamma:missingCandidateUnion', ...
        'Layer 2 must record the fixed-layer candidate union.');

    primaryIDs=string(layer2.layer3Union.candidate_model_ids(:));
    required=["M05";"M09";"M01";"M10";"M02"];
    assert(all(ismember(required,primaryIDs)), ...
        'run_layer3_gamma:candidateSet', ...
        'The expected frozen Layer-1/Layer-2 candidate union is incomplete.');
    robustnessIDs=unique([primaryIDs;"M04";"M08"],'stable');
    registry=getModelRegistry('layer3','c');
    assert(numel(registry)==10 && all(isnan([registry.fixed_gamma])));
    assert(all(strcmp({registry.gamma_mode},'estimated')));

    matFile=fullfile(outputDir,'layer3_gamma_summary.mat');
    csvFile=fullfile(outputDir,'layer3_gamma_summary.csv');
    checkpointFile=fullfile(phase2Root,'tmp', ...
        'layer3_freefit_checkpoint.mat');
    if options.reuse_saved_results
        saved=load(matFile);
        figureFiles=makeLayer3Figures(saved.gammaSummary, ...
            saved.caseSummary,saved.gammaProfiles, ...
            saved.robustnessSummary,saved.noiseDiagnostic,figureDir);
        results=assembleResults(saved,matFile,csvFile,figureFiles);
        fprintf('Regenerated %d Layer 3 figure files from saved results.\n', ...
            numel(figureFiles));
        return
    end

    fprintf('\n============================================================\n');
    fprintf('LAYER 3: estimate gamma in sigma(x)=tau*x^gamma\n');
    fprintf('357 wells, N0=1,...,18, %d transitions (%d positive pairs)\n', ...
        numel(transitions.x_from), ...
        nnz(transitions.x_from>0 & transitions.x_to>0));
    fprintf('Primary fixed-layer union: %s\n', ...
        strjoin(cellstr(primaryIDs),', '));
    fprintf('Model-free preview: beta=%.4f [%.4f, %.4f], gamma=%.4f\n', ...
        diagnostic.beta,diagnostic.beta_ci_low, ...
        diagnostic.beta_ci_high,diagnostic.gamma_preview);
    fprintf('============================================================\n');

% Fit the primary union plus weak-only benchmarks with free gamma.
    fitIDs=robustnessIDs;
    fitOptions=commonFitOptions(options);
    checkpointLoaded=false;
    if options.reuse_freefit_checkpoint && isfile(checkpointFile)
        checkpoint=load(checkpointFile,'freeFits','fitIDs');
        if isequal(string(checkpoint.fitIDs(:)),fitIDs)
            freeFits=checkpoint.freeFits;
            checkpointLoaded=true;
            fprintf('\nLoaded %d free-gamma fits from checkpoint.\n', ...
                numel(freeFits));
        end
    end
    if ~checkpointLoaded
        freeFits=cell(numel(fitIDs),1);
        for q=1:numel(fitIDs)
            id=fitIDs(q);
            model=findModel(registry,id);
            fixed1=findSavedFit(layer1,id);
            fixedHalf=findSavedFit(layer2,id);
            starts=buildFreeStarts(model,fixed1,fixedHalf, ...
                diagnostic.gamma_preview,options.free_n_starts, ...
                options.seed+100*q);
            localOptions=fitOptions;
            localOptions.seed=options.seed+100*q;
            localOptions.start_points=starts;
            fprintf('\nFree-gamma fit %s (%d of %d) ...\n', ...
                id,q,numel(fitIDs));
            fit=fitOneModel(model,transitions,localOptions);
            freeFits{q}=fit;
            fprintf('  NLL=%.6f, gamma=%.8f, %s\n',fit.nll, ...
                parameterValue(fit,'gamma'),biologicalRegion(model,fit));
        end
        save(checkpointFile,'freeFits','fitIDs','-v7.3');
    end

% Profile gamma for every model in the frozen primary union. A profile point
% can expose and repair a poor unrestricted local optimum.
    gammaProfiles=repmat(emptyGammaProfile(),numel(primaryIDs),1);
    for q=1:numel(primaryIDs)
        id=primaryIDs(q);
        model=findModel(registry,id);
        fit=getFit(freeFits,fitIDs,id);
        fixed1=findSavedFit(layer1,id);
        fixedHalf=findSavedFit(layer2,id);
        baseStarts=buildFreeStarts(model,fixed1,fixedHalf, ...
            diagnostic.gamma_preview,options.profile_start_count, ...
            options.seed+500+q);
        fprintf('\nProfiling gamma for %s (%d of %d) ...\n', ...
            id,q,numel(primaryIDs));
        profile=profileGamma(model,fit,transitions,fitOptions, ...
            options,baseStarts);
        if profile.best_nll<fit.nll-1e-4
            fprintf(['  Profile improved unrestricted NLL by %.6g; ', ...
                'polishing free fit.\n'],fit.nll-profile.best_nll);
            localOptions=fitOptions;
            localOptions.seed=options.seed+900+q;
            localOptions.start_points=uniqueStarts( ...
                [fit.parameters;profile.best_parameters;baseStarts],model);
            candidate=fitOneModel(model,transitions,localOptions);
            if candidate.nll<fit.nll
                fit=candidate;
                freeFits{fitIDs==id}=fit;
            end
            profile=profileGamma(model,fit,transitions,fitOptions, ...
                options,baseStarts);
        end
        gammaProfiles(q)=profile;
        fprintf('  gamma=%.7f, formal profile 95%% CI [%.7f, %.7f]; %s\n', ...
            profile.gamma_hat,profile.ci_low,profile.ci_high,profile.status);
    end

% Rebuild summaries after any profile-driven polishing and select the common
% gamma used for the central drift robustness comparison.
    freeSummary=summarizeFreeFits(registry,freeFits,fitIDs,options);
    primaryFree=freeSummary(ismember(freeSummary.model_id,primaryIDs),:);
    primaryFree=sortrows(primaryFree,'AICc');
    gammaSelection=selectGammaEstimate(primaryFree);
    gammaHat=gammaSelection.gamma_hat;

% Refit all robustness models at the common estimated gamma.
    estimatedCaseFits=cell(numel(robustnessIDs),1);
    for q=1:numel(robustnessIDs)
        id=robustnessIDs(q);
        model=findModel(registry,id);
        freeFit=getFit(freeFits,fitIDs,id);
        fixed1=findSavedFit(layer1,id);
        fixedHalf=findSavedFit(layer2,id);
        starts=uniqueStarts([freeFit.parameters; ...
            mapFixedFit(fixed1,model,1); ...
            mapFixedFit(fixedHalf,model,0.5)],model);
        [theta,nll,exitflag]=fitAtFixedGamma(model,transitions, ...
            gammaHat,starts,fitOptions,options);
        estimatedCaseFits{q}=makeFixedFit(model,theta,nll,exitflag, ...
            transitions,fitOptions,options,'common estimated gamma');
    end

% Three-case model comparison and endpoint LRTs for each primary drift.
    caseSummary=buildCaseSummary(primaryIDs,registry,freeFits,fitIDs, ...
        gammaProfiles,layer1,layer2,transitions,fitOptions,options);
    gammaTests=buildGammaTests(caseSummary);
    gammaSummary=buildGammaSummary(primaryIDs,caseSummary, ...
        gammaProfiles,freeSummary,diagnostic);

% Allee-versus-no-Allee robustness at both endpoints and common gammaHat.
    robustnessSummary=buildRobustnessSummary(registry,layer1,layer2, ...
        estimatedCaseFits,robustnessIDs,gammaHat,options);
    cooperationConclusion=summarizeCooperation( ...
        robustnessSummary,gammaHat);

    noiseDiagnostic=diagnostic;
    noiseDiagnostic.selected_model=gammaSelection.model_id;
    noiseDiagnostic.gamma_hat=gammaSelection.gamma_hat;
    noiseDiagnostic.selection_status=gammaSelection.status;
    selectedProfile=gammaProfiles(primaryIDs==gammaSelection.model_id);
    noiseDiagnostic.gamma_profile_ci=[selectedProfile.ci_low, ...
        selectedProfile.ci_high];
    noiseDiagnostic.estimated_beta=2*gammaSelection.gamma_hat;
    noiseDiagnostic.profile_agrees_with_binned= ...
        intervalsOverlap(noiseDiagnostic.gamma_profile_ci, ...
        [max(0.5,diagnostic.gamma_ci_low), ...
        min(1,diagnostic.gamma_ci_high)]);

    provenance=struct();
    provenance.created=datetime('now','TimeZone','local');
    provenance.driver=mfilename;
    provenance.processed_file=processedFile;
    provenance.processed_source=data.meta.source_file;
    provenance.layer1_file=layer1File;
    provenance.layer2_file=layer2File;
    provenance.n_wells=data.raw.n_selected;
    provenance.N0=data.raw.N0_list;
    provenance.n_transitions_total=numel(transitions.x_from);
    provenance.n_transitions_positive_endpoints= ...
        nnz(transitions.x_from>0 & transitions.x_to>0);
    provenance.n_excluded_nonpositive= ...
        provenance.n_transitions_total- ...
        provenance.n_transitions_positive_endpoints;
    provenance.matlab_version=version;
    provenance.matlab_release=version('-release');
    provenance.gamma_bounds=[0.5,1];
    provenance.diffusion='sigma(x)=tau*x^gamma';
    provenance.reported_likelihood=sprintf( ...
        'Ait-Sahalia order %d',options.ait_order);
    provenance.primary_model_ids=primaryIDs;
    provenance.robustness_model_ids=robustnessIDs;

    save(matFile,'registry','primaryIDs','robustnessIDs','freeFits', ...
        'freeSummary','gammaProfiles','caseSummary','gammaTests', ...
        'gammaSummary','gammaSelection','estimatedCaseFits', ...
        'robustnessSummary','cooperationConclusion','noiseDiagnostic', ...
        'options','provenance','-v7.3');
    writetable(gammaSummary,csvFile);
    figureFiles=makeLayer3Figures(gammaSummary,caseSummary, ...
        gammaProfiles,robustnessSummary,noiseDiagnostic,figureDir);
    if isfile(checkpointFile), delete(checkpointFile); end

    saved=load(matFile);
    results=assembleResults(saved,matFile,csvFile,figureFiles);
    fprintf('\nSelected conditional gamma source: %s, gamma=%.7f\n', ...
        gammaSelection.model_id,gammaSelection.gamma_hat);
    fprintf('Selection status: %s\n',gammaSelection.status);
    fprintf('Cooperation at preferred gamma: %s\n', ...
        cooperationConclusion.estimated_gamma_statement);
    fprintf('Saved %s\nSaved %s\n',matFile,csvFile);
end

% =========================================================================
% Free-gamma fitting and parameter mapping
% =========================================================================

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

function starts=expandStarts(starts,model,targetCount,seed)
    starts=uniqueStarts(starts,model);
    lb=double(model.lower_bounds(:).');
    ub=double(model.upper_bounds(:).');
    pairs=hyperPairs(model);
    transformOptions=struct('ordered_pairs',pairs,'ordering_gap',1e-8);
    rng(seed,'twister');
    base=starts;
    attempt=0;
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
    lb=double(model.lower_bounds(:).');
    ub=double(model.upper_bounds(:).');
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
% Gamma profile
% =========================================================================

function profile=profileGamma(model,fit,transitions,fitOptions, ...
        options,baseStarts)
    gammaIndex=find(strcmp(model.parameter_names,'gamma'),1);
    gammaHat=fit.parameters(gammaIndex);
    coarseGrid=linspace(0.5,1,options.profile_points).';
    if gammaHat<=0.500001
        localGrid=0.5+[0;5e-5;1e-4;2.5e-4;5e-4; ...
            1e-3;2.5e-3;5e-3;1e-2];
    elseif gammaHat>=0.999999
        localGrid=1-[1e-2;5e-3;2.5e-3;1e-3;5e-4; ...
            2.5e-4;1e-4;5e-5;0];
    else
        localOffsets=[-0.0125;-0.01;-0.0075;-0.005;-0.0025; ...
            0;0.0025;0.005;0.0075;0.01;0.0125];
        localGrid=gammaHat+localOffsets;
    end
    localGrid=min(max(localGrid,0.5),1);
    grid=unique(round([coarseGrid;localGrid;gammaHat;0.5;1],12));
    grid=sort(grid);
    n=numel(grid);
    nll=inf(n,1);
    theta=nan(n,numel(fit.parameters));
    exitflag=nan(n,1);
    [~,order]=sort(abs(grid-gammaHat));
    warm=fit.parameters;
    for s=1:n
        j=order(s);
        fprintf('    gamma profile point %d/%d: %.6f\n',s,n,grid(j));
        starts=uniqueStarts([warm;fit.parameters;baseStarts],model);
        [theta(j,:),nll(j),exitflag(j)]=fitAtFixedGamma( ...
            model,transitions,grid(j),starts,fitOptions,options);
        if isfinite(nll(j)) && nll(j)<fitOptions.penalty, warm=theta(j,:); end
    end
    [bestNLL,bestIndex]=min(nll);
    baseline=min(fit.nll,bestNLL);
    LR=2.*max(0,nll-baseline);
    critical=chiSquareOneCritical(options.profile_confidence);
    [ciLow,ciHigh]=connectedInterval(grid,LR,gammaHat,critical);
    finite=isfinite(nll) & nll<fitOptions.penalty/10;
    [~,center]=min(LR);
    leftResolved=center==1 || any(finite(1:center) & LR(1:center)>critical);
    rightResolved=center==n || any(finite(center:end) & LR(center:end)>critical);
    details=fit.likelihood_details;
    guardActive=details.max_standardized_drift >= ...
        0.98*fitOptions.max_standardized_drift;
    reliable=leftResolved && rightResolved && ~guardActive && ...
        fit.converged && details.trim_fraction<=options.max_trim_fraction;
    if guardActive
        status="unreliable: fit lies on Ait-Sahalia validity guard";
    elseif ~leftResolved || ~rightResolved
        status="unreliable: profile does not resolve the confidence set";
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
    profile.ci_low=ciLow;
    profile.ci_high=ciHigh;
    profile.confidence=options.profile_confidence;
    profile.critical_LR=critical;
    profile.at_lower_bound=gammaHat<=0.500001;
    profile.at_upper_bound=gammaHat>=0.999999;
    profile.reliable=reliable;
    profile.status=status;
    profile.grid=grid;
    profile.nll=nll;
    profile.likelihood_ratio=LR;
    profile.parameters=theta;
    profile.exitflag=exitflag;
    profile.best_nll=bestNLL;
    profile.best_parameters=theta(bestIndex,:);
    profile.baseline_nll=baseline;
end

function [thetaBest,nllBest,exitBest]=fitAtFixedGamma( ...
        model,transitions,gammaValue,starts,fitOptions,options)
    gammaIndex=find(strcmp(model.parameter_names,'gamma'),1);
    lb=double(model.lower_bounds(:).');
    ub=double(model.upper_bounds(:).');
    objective=@(theta) safeAitObjective( ...
        theta,model,transitions,fitOptions);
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

function [low,high]=connectedInterval(grid,LR,estimate,critical)
    [~,center]=min(abs(grid-estimate));
    if LR(center)>critical, [~,center]=min(LR); end
    left=find(LR(1:center)>critical,1,'last');
    if isempty(left), low=grid(1);
    else, low=linearCrossing(grid(left:left+1),LR(left:left+1),critical);
    end
    relative=find(LR(center+1:end)>critical,1,'first');
    if isempty(relative), high=grid(end);
    else
        right=center+relative;
        high=linearCrossing(grid(right-1:right), ...
            LR(right-1:right),critical);
    end
end

function value=linearCrossing(x,y,target)
    if abs(diff(y))<eps, value=mean(x);
    else, value=x(1)+(target-y(1))*diff(x)/diff(y);
    end
    value=max(min(value,max(x)),min(x));
end

% =========================================================================
% Summaries and scientific comparisons
% =========================================================================

function summary=summarizeFreeFits(registry,fits,ids,options)
    n=numel(ids);
    model_id=strings(n,1); model_name=strings(n,1);
    growth_type=strings(n,1); allee_type=strings(n,1);
    k=zeros(n,1); n_transitions=zeros(n,1); logLik=zeros(n,1);
    AIC=zeros(n,1); AICc=zeros(n,1); BIC=zeros(n,1);
    gamma=nan(n,1); tau=nan(n,1);
    converged=false(n,1); bound_hit=false(n,1);
    gamma_at_lower_bound=false(n,1); gamma_at_upper_bound=false(n,1);
    validity_guard_active=false(n,1); reported_fit_reliable=false(n,1);
    biological_region=strings(n,1); parameters=strings(n,1);
    for q=1:n
        fit=fits{q}; model=findModel(registry,ids(q));
        model_id(q)=ids(q); model_name(q)=string(model.model_name);
        growth_type(q)=string(model.growth_type);
        allee_type(q)=string(model.allee_type);
        k(q)=fit.k; n_transitions(q)=fit.n_transitions;
        logLik(q)=fit.logLik; AIC(q)=fit.AIC;
        AICc(q)=fit.AICc; BIC(q)=fit.BIC;
        gamma(q)=parameterValue(fit,'gamma');
        tau(q)=parameterValue(fit,'tau');
        converged(q)=fit.converged; bound_hit(q)=fit.bound_hits.any;
        gamma_at_lower_bound(q)=gamma(q)<=0.500001;
        gamma_at_upper_bound(q)=gamma(q)>=0.999999;
        details=fit.likelihood_details;
        validity_guard_active(q)=details.max_standardized_drift >= ...
            0.98*options.max_standardized_drift;
        reported_fit_reliable(q)=fit.converged && ...
            fit.nll<options.penalty && ~validity_guard_active(q) && ...
            details.trim_fraction<=options.max_trim_fraction;
        biological_region(q)=biologicalRegion(model,fit);
        parameters(q)=parameterString(fit.parameter_names,fit.parameters);
    end
    delta_AIC=AIC-min(AIC); delta_AICc=AICc-min(AICc);
    delta_BIC=BIC-min(BIC);
    AIC_weight=informationWeights(AIC);
    AICc_weight=informationWeights(AICc);
    BIC_weight=informationWeights(BIC);
    summary=table(model_id,model_name,growth_type,allee_type,k, ...
        n_transitions,logLik,AIC,AICc,BIC,delta_AIC,delta_AICc, ...
        delta_BIC,AIC_weight,AICc_weight,BIC_weight,gamma,tau, ...
        gamma_at_lower_bound,gamma_at_upper_bound,converged,bound_hit, ...
        validity_guard_active,reported_fit_reliable,biological_region, ...
        parameters);
    summary=sortrows(summary,'AICc');
    summary.rank_AICc=(1:height(summary)).';
    summary=movevars(summary,'rank_AICc','Before','model_id');
end

function selection=selectGammaEstimate(primarySummary)
    primarySummary=sortrows(primarySummary,'AICc');
    primarySummary.delta_AICc= ...
        primarySummary.AICc-min(primarySummary.AICc);
    formal=primarySummary(1,:);
    reliable=primarySummary.reported_fit_reliable;
    selection=struct();
    selection.formal_model_id=formal.model_id;
    selection.formal_gamma=formal.gamma;
    if formal.reported_fit_reliable
        selected=formal;
        status="selected from validity-qualified formal AICc winner";
    elseif any(reliable & primarySummary.delta_AICc<=6)
        candidates=primarySummary(reliable & primarySummary.delta_AICc<=6,:);
        candidates=sortrows(candidates,'AICc');
        selected=candidates(1,:);
        status="selected from competitive validity-qualified candidate";
    else
        selected=formal;
        status=[ ...
            "conditional formal estimate: numerical winner fails the "; ...
            "Ait-Sahalia validity guard and no reliable candidate is competitive"];
    end
    selection.model_id=selected.model_id;
    selection.gamma_hat=selected.gamma;
    selection.selected_fit_reliable=selected.reported_fit_reliable;
    selection.status=join(status,"");
end

function summary=buildCaseSummary(primaryIDs,registry,freeFits,fitIDs, ...
        profiles,layer1,layer2,transitions,fitOptions,options)
    rows=cell(numel(primaryIDs)*3,1); cursor=0;
    for q=1:numel(primaryIDs)
        id=primaryIDs(q); model=findModel(registry,id);
        freeFit=getFit(freeFits,fitIDs,id);
        profile=profiles(q);
        half=bestEndpointFit(model,profile,0.5, ...
            findSavedFit(layer2,id),transitions,fitOptions,options);
        one=bestEndpointFit(model,profile,1, ...
            findSavedFit(layer1,id),transitions,fitOptions,options);
        freeFit.reliable=isReliable(freeFit,options);
        freeFit.source='free-gamma fit';
        cursor=cursor+1; rows{cursor}=caseRow(model,half,"gamma=1/2",0.5);
        cursor=cursor+1; rows{cursor}=caseRow(model,one,"gamma=1",1);
        cursor=cursor+1; rows{cursor}=caseRow(model,freeFit,"gamma free", ...
            parameterValue(freeFit,'gamma'));
    end
    summary=vertcat(rows{:});
end

function fit=bestEndpointFit(model,profile,gamma,savedFit, ...
        transitions,fitOptions,options)
    [~,j]=min(abs(profile.grid-gamma));
    profiled=makeFixedFit(model,profile.parameters(j,:), ...
        profile.nll(j),profile.exitflag(j),transitions,fitOptions, ...
        options,'profile endpoint');
    if savedFit.nll<=profiled.nll
        theta=mapFixedFit(savedFit,model,gamma);
        fit=makeFixedFit(model,theta,savedFit.nll,savedFit.exitflag, ...
            transitions,fitOptions,options,'saved fixed-layer fit');
    else
        fit=profiled;
    end
end

function row=caseRow(model,fit,caseName,gamma)
    row=table(string(model.model_id),string(caseName),gamma,fit.k, ...
        fit.n_transitions,fit.logLik,fit.AIC,fit.AICc,fit.BIC, ...
        fit.converged,fit.bound_hits.any,fit.reliable, ...
        string(biologicalRegion(model,fit)),string(fit.source), ...
        string(parameterString(fit.parameter_names,fit.parameters)), ...
        'VariableNames',{'model_id','gamma_case','gamma','k', ...
        'n_transitions','logLik','AIC','AICc','BIC','converged', ...
        'bound_hit','reliable','biological_region','source','parameters'});
end

function tests=buildGammaTests(caseSummary)
    ids=unique(caseSummary.model_id,'stable');
    rows=cell(2*numel(ids),1); cursor=0;
    for q=1:numel(ids)
        block=caseSummary(caseSummary.model_id==ids(q),:);
        free=block(block.gamma_case=="gamma free",:);
        for fixedName=["gamma=1/2","gamma=1"]
            fixed=block(block.gamma_case==fixedName,:);
            LR=max(0,2*(free.logLik-fixed.logLik));
            if LR<=1e-10, p=1;
            else, p=0.5*erfc(sqrt(LR/2));
            end
            cursor=cursor+1;
            rows{cursor}=table(ids(q),fixedName,"gamma free", ...
                LR,p,free.AICc-fixed.AICc,free.BIC-fixed.BIC, ...
                "0.5 chi0^2 + 0.5 chi1^2 endpoint reference", ...
                'VariableNames',{'model_id','null_case', ...
                'alternative_case','LR_statistic','p_value', ...
                'delta_AICc_free_minus_fixed','delta_BIC_free_minus_fixed', ...
                'reference'});
        end
    end
    tests=vertcat(rows{:});
end

function summary=buildGammaSummary(primaryIDs,caseSummary,profiles, ...
        freeSummary,diagnostic)
    n=numel(primaryIDs);
    model_id=primaryIDs; model_name=strings(n,1);
    biological_region=strings(n,1);
    logLik_half=nan(n,1); logLik_one=nan(n,1); logLik_free=nan(n,1);
    AICc_half=nan(n,1); AICc_one=nan(n,1); AICc_free=nan(n,1);
    BIC_half=nan(n,1); BIC_one=nan(n,1); BIC_free=nan(n,1);
    gamma_hat=nan(n,1); gamma_CI_low=nan(n,1); gamma_CI_high=nan(n,1);
    gamma_profile_reliable=false(n,1); gamma_profile_status=strings(n,1);
    free_fit_reliable=false(n,1); model_free_agreement=false(n,1);
    for q=1:n
        block=caseSummary(caseSummary.model_id==model_id(q),:);
        half=block(block.gamma_case=="gamma=1/2",:);
        one=block(block.gamma_case=="gamma=1",:);
        free=block(block.gamma_case=="gamma free",:);
        fs=freeSummary(freeSummary.model_id==model_id(q),:);
        model_name(q)=fs.model_name;
        biological_region(q)=fs.biological_region;
        logLik_half(q)=half.logLik; logLik_one(q)=one.logLik;
        logLik_free(q)=free.logLik;
        AICc_half(q)=half.AICc; AICc_one(q)=one.AICc;
        AICc_free(q)=free.AICc;
        BIC_half(q)=half.BIC; BIC_one(q)=one.BIC; BIC_free(q)=free.BIC;
        gamma_hat(q)=profiles(q).gamma_hat;
        gamma_CI_low(q)=profiles(q).ci_low;
        gamma_CI_high(q)=profiles(q).ci_high;
        gamma_profile_reliable(q)=profiles(q).reliable;
        gamma_profile_status(q)=profiles(q).status;
        free_fit_reliable(q)=fs.reported_fit_reliable;
        model_free_agreement(q)=intervalsOverlap( ...
            [gamma_CI_low(q),gamma_CI_high(q)], ...
            [max(0.5,diagnostic.gamma_ci_low), ...
            min(1,diagnostic.gamma_ci_high)]);
    end
    estimated_noise_slope=2.*gamma_hat;
    summary=table(model_id,model_name,biological_region, ...
        logLik_half,logLik_one,logLik_free,AICc_half,AICc_one,AICc_free, ...
        BIC_half,BIC_one,BIC_free,gamma_hat,gamma_CI_low,gamma_CI_high, ...
        estimated_noise_slope,gamma_profile_reliable, ...
        gamma_profile_status,free_fit_reliable,model_free_agreement);
    summary=sortrows(summary,'AICc_free');
    summary.rank_free_AICc=(1:height(summary)).';
    summary=movevars(summary,'rank_free_AICc','Before','model_id');
end

function summary=buildRobustnessSummary(registry,layer1,layer2, ...
        estimatedFits,estimatedIDs,gammaHat,options)
    definitions={ ...
        'Weak versus none, exponential','M01','M04','weak_boundary'; ...
        'Signed flexible versus none, exponential','M01','M05','nonregular'; ...
        'Weak versus none, logistic','M02','M08','weak_boundary'; ...
        'Signed flexible versus none, logistic','M02','M09','nonregular'; ...
        'Hyper versus none, logistic','M02','M10','nonregular'};
    cases=["gamma=1/2","gamma=1","gamma=estimated"];
    rows=cell(size(definitions,1)*numel(cases),1); cursor=0;
    for c=1:numel(cases)
        for q=1:size(definitions,1)
            nullID=string(definitions{q,2});
            altID=string(definitions{q,3});
            if cases(c)=="gamma=1/2"
                nullFit=findSavedFit(layer2,nullID);
                altFit=findSavedFit(layer2,altID);
                gamma=0.5;
            elseif cases(c)=="gamma=1"
                nullFit=findSavedFit(layer1,nullID);
                altFit=findSavedFit(layer1,altID);
                gamma=1;
            else
                nullFit=estimatedFits{estimatedIDs==nullID};
                altFit=estimatedFits{estimatedIDs==altID};
                gamma=gammaHat;
            end
            altModel=findModel(registry,altID);
            LR=max(0,2*(altFit.logLik-nullFit.logLik));
            deltaK=altFit.k-nullFit.k;
            reference="nonregular; parametric bootstrap required";
            p=NaN;
            if strcmp(definitions{q,4},'weak_boundary')
                if LR<=1e-10, p=1; else, p=0.5*erfc(sqrt(LR/2)); end
                reference="screening 0.5 chi0^2 + 0.5 chi1^2";
            end
            region=biologicalRegion(altModel,altFit);
            reliable=isReliable(nullFit,options) && ...
                isReliable(altFit,options);
            cooperation=hasCooperation(altModel,altFit);
            deltaAICc=altFit.AICc-nullFit.AICc;
            deltaBIC=altFit.BIC-nullFit.BIC;
            required=reliable && cooperation && deltaAICc<=-6 && ...
                ~strcmp(altModel.allee_type,'hyper');
            cursor=cursor+1;
            rows{cursor}=table(string(definitions{q,1}),cases(c),gamma, ...
                nullID,altID,deltaK,nullFit.logLik,altFit.logLik,LR,p, ...
                deltaAICc,deltaBIC,reliable,string(region),cooperation, ...
                required,reference, ...
                'VariableNames',{'comparison','gamma_case','gamma', ...
                'null_id','alternative_id','delta_k','logLik_null', ...
                'logLik_alternative','LR_statistic','p_value', ...
                'delta_AICc_alternative_minus_null', ...
                'delta_BIC_alternative_minus_null','comparison_reliable', ...
                'alternative_region','cooperation_present', ...
                'cooperation_required','reference'});
        end
    end
    summary=vertcat(rows{:});
end

function conclusion=summarizeCooperation(summary,gammaHat)
    cases=unique(summary.gamma_case,'stable');
    conclusion=struct();
    for q=1:numel(cases)
        block=summary(summary.gamma_case==cases(q) & ...
            ~contains(summary.comparison,"Hyper"),:);
        reliable=block(block.comparison_reliable,:);
        required=any(reliable.cooperation_required);
        weakRequired=any(reliable.cooperation_required & ...
            contains(reliable.comparison,"Weak"));
        field=matlab.lang.makeValidName(char(cases(q)));
        conclusion.(field)=struct( ...
            'any_cooperation_required',required, ...
            'weak_cooperation_required',weakRequired, ...
            'n_reliable_comparisons',height(reliable));
    end
    estimated=summary(summary.gamma_case=="gamma=estimated" & ...
        ~contains(summary.comparison,"Hyper"),:);
    if isempty(estimated(estimated.comparison_reliable,:))
        statement=sprintf(['Indeterminate at gamma=%.6g: no standard ', ...
            'Allee/no-Allee comparison passes the likelihood-validity checks.'], ...
            gammaHat);
    elseif any(estimated.cooperation_required)
        statement=sprintf( ...
            'Cooperation remains required at gamma=%.6g.',gammaHat);
    else
        statement=sprintf( ...
            'Cooperation is not required at gamma=%.6g.',gammaHat);
    end
    conclusion.estimated_gamma=gammaHat;
    conclusion.estimated_gamma_statement=string(statement);
    conclusion.rule=[ ...
        "Required means a validity-qualified biological-cooperation fit "; ...
        "improves AICc by at least 6 over its matched no-Allee model. "; ...
        "Hyper models are reported separately and do not count as Johnson-type cooperation."];
end

% =========================================================================
% Fixed-case fit construction
% =========================================================================

function fit=makeFixedFit(model,theta,nll,exitflag,transitions, ...
        fitOptions,options,source)
    [evaluatedNLL,details]=negLogLikAitSahalia(theta,transitions, ...
        model,fitOptions.ait_order,fitOptions);
    if isfinite(evaluatedNLL) && evaluatedNLL<fitOptions.penalty
        nll=evaluatedNLL;
    end
    k=model.number_of_parameters-1;
    criteria=computeInformationCriteria(-nll,k,details.n_used);
    gammaIndex=find(strcmp(model.parameter_names,'gamma'),1);
    free=setdiff(1:model.number_of_parameters,gammaIndex,'stable');
    lb=model.lower_bounds; ub=model.upper_bounds;
    tol=1e-6.*max(1,ub-lb);
    lower=theta-lb<=tol; upper=ub-theta<=tol;
    fit=struct();
    fit.model_id=model.model_id;
    fit.model_name=model.model_name;
    fit.parameter_names=model.parameter_names;
    fit.parameters=theta;
    fit.lower_bounds=lb; fit.upper_bounds=ub;
    fit.bound_hits=struct('lower',lower,'upper',upper, ...
        'any',any(lower(free)|upper(free)));
    fit.nll=nll; fit.logLik=-nll;
    fit.AIC=criteria.AIC; fit.AICc=criteria.AICc; fit.BIC=criteria.BIC;
    fit.k=k; fit.n_transitions=details.n_used;
    fit.n_excluded_nonpositive=details.n_excluded_nonpositive;
    fit.likelihood_details=details;
    fit.exitflag=exitflag; fit.converged=exitflag>=0 && nll<options.penalty;
    fit.reliable=isReliable(fit,options);
    fit.source=source;
end

% =========================================================================
% Figures
% =========================================================================

function files=makeLayer3Figures(gammaSummary,caseSummary,profiles, ...
        robustness,diagnostic,figureDir)
    files={};
    ids=gammaSummary.model_id;

% Figure 1: three gamma cases and profile intervals.
    f=figure('Visible','off','Color','w','Position',[60 60 1280 620]);
    tiledlayout(1,2,'TileSpacing','compact','Padding','compact');
    nexttile;
    values=nan(height(gammaSummary),3);
    for q=1:height(gammaSummary)
        block=caseSummary(caseSummary.model_id==ids(q),:);
        raw=[block.AICc(block.gamma_case=="gamma=1/2"), ...
            block.AICc(block.gamma_case=="gamma=1"), ...
            block.AICc(block.gamma_case=="gamma free")];
        values(q,:)=raw-min(raw);
    end
    bar(categorical(ids,ids,'Ordinal',true),log10(1+values),'grouped');
    ylabel('log_{10}(1 + delta AICc within drift)');
    title('Demographic, environmental, and free gamma');
    legend({'gamma=1/2','gamma=1','gamma free'},'Location','northwest');
    grid on;

    nexttile;
    x=(1:height(gammaSummary)).';
    low=gammaSummary.gamma_hat-gammaSummary.gamma_CI_low;
    high=gammaSummary.gamma_CI_high-gammaSummary.gamma_hat;
    errorbar(x,gammaSummary.gamma_hat,low,high,'o', ...
        'LineWidth',1.4,'MarkerFaceColor',[0.1 0.45 0.8]);
    hold on;
    xlim([0.5,height(gammaSummary)+0.5]);
    patch([0.5,height(gammaSummary)+0.5,height(gammaSummary)+0.5,0.5], ...
        [max(0.5,diagnostic.gamma_ci_low), ...
        max(0.5,diagnostic.gamma_ci_low), ...
        min(1,diagnostic.gamma_ci_high), ...
        min(1,diagnostic.gamma_ci_high)], ...
        [0.85 0.85 0.85],'FaceAlpha',0.45,'EdgeColor','none');
    errorbar(x,gammaSummary.gamma_hat,low,high,'o', ...
        'LineWidth',1.4,'MarkerFaceColor',[0.1 0.45 0.8]);
    yline(0.5,'--','demographic'); yline(1,'--','environmental');
    xticks(x); xticklabels(ids);
    ylim([0.4,1.03]); ylabel('gamma and formal 95% profile interval');
    title(sprintf('Binned preview gamma=%.3f [%.3f, %.3f]', ...
        diagnostic.gamma_preview,diagnostic.gamma_ci_low, ...
        diagnostic.gamma_ci_high));
    grid on;
    sgtitle('Layer 3 noise-mechanism inference');
    files=saveFigurePair(f,figureDir,'layer3_noise_mechanism',files);

% Figure 2: profile likelihoods.
    f=figure('Visible','off','Color','w','Position',[60 40 1100 820]);
    tiledlayout(3,2,'TileSpacing','compact','Padding','compact');
    for q=1:numel(profiles)
        nexttile;
        plot(profiles(q).grid,profiles(q).likelihood_ratio, ...
            '-o','LineWidth',1.2,'MarkerSize',3);
        yline(profiles(q).critical_LR,'--');
        xline(0.5,':'); xline(1,':');
        xlim([0.5,1]);
        finite=profiles(q).likelihood_ratio( ...
            isfinite(profiles(q).likelihood_ratio));
        if isempty(finite), ymax=8; else, ymax=max(8,min(35,max(finite)+1)); end
        ylim([0,ymax]); xlabel('gamma');
        ylabel('2[profile NLL - minimum]');
        title(profiles(q).model_id+" ("+profiles(q).status+")");
        grid on;
    end
    sgtitle('Layer 3 profile likelihoods for gamma');
    files=saveFigurePair(f,figureDir,'layer3_gamma_profiles',files);

% Figure 3: Allee/no-Allee robustness.
    f=figure('Visible','off','Color','w','Position',[60 60 1200 650]);
    comparisons=unique(robustness.comparison,'stable');
    cases=["gamma=1/2","gamma=1","gamma=estimated"];
    matrix=nan(numel(comparisons),numel(cases));
    reliable=false(size(matrix)); required=false(size(matrix));
    for i=1:numel(comparisons)
        for j=1:numel(cases)
            row=robustness(robustness.comparison==comparisons(i) & ...
                robustness.gamma_case==cases(j),:);
            matrix(i,j)=row.delta_AICc_alternative_minus_null;
            reliable(i,j)=row.comparison_reliable;
            required(i,j)=row.cooperation_required;
        end
    end
    displayMatrix=sign(matrix).*log10(1+abs(matrix));
    imagesc(displayMatrix);
    colormap(redBlueMap(257)); colorbar;
    xticks(1:numel(cases)); xticklabels(cases);
    yticks(1:numel(comparisons)); yticklabels(comparisons);
    xlabel('Noise case'); ylabel('Allee comparison');
    title(['Signed log_{10}(1+|delta AICc|): negative favors Allee; ', ...
        'x = invalid, * = cooperation required']);
    hold on;
    for i=1:size(matrix,1)
        for j=1:size(matrix,2)
            if ~reliable(i,j)
                text(j,i,'x','HorizontalAlignment','center', ...
                    'FontSize',14,'FontWeight','bold');
            elseif required(i,j)
                text(j,i,'*','HorizontalAlignment','center', ...
                    'FontSize',16,'FontWeight','bold');
            end
        end
    end
    files=saveFigurePair(f,figureDir,'layer3_allee_robustness',files);
end

function map=redBlueMap(n)
    if nargin<1, n=257; end
    half=floor(n/2);
    blue=[linspace(0.1,1,half).',linspace(0.25,1,half).',ones(half,1)];
    red=[ones(n-half,1),linspace(1,0.2,n-half).', ...
        linspace(1,0.1,n-half).'];
    map=[blue;red];
end

function files=saveFigurePair(f,folder,stem,files)
    png=fullfile(folder,[stem '.png']);
    pdf=fullfile(folder,[stem '.pdf']);
    exportgraphics(f,png,'Resolution',300);
    exportgraphics(f,pdf,'ContentType','vector');
    close(f);
    files=[files,{png,pdf}];
end

% =========================================================================
% Utilities
% =========================================================================

function diagnostic=extractNoiseDiagnostic(diagnostics)
    full=diagnostics.full;
    diagnostic=struct();
    diagnostic.beta=full.noise_slope;
    diagnostic.beta_ci_low=full.noise_slope_CI(1);
    diagnostic.beta_ci_high=full.noise_slope_CI(2);
    diagnostic.gamma_preview=full.gamma_preview;
    diagnostic.gamma_ci_low=full.gamma_preview_CI(1);
    diagnostic.gamma_ci_high=full.gamma_preview_CI(2);
    diagnostic.method=[ ...
        "Weighted binned log-variance slope with 1000 whole-well "; ...
        "bootstrap replicates; beta=2*gamma is an exploratory relation."];
end

function model=findModel(registry,id)
    index=find(strcmp({registry.model_id},char(id)),1);
    assert(~isempty(index),'Unknown model ID %s.',id);
    model=registry(index);
end

function fit=findSavedFit(saved,id)
    index=find(strcmp({saved.reportedFits.model_id},char(id)),1);
    assert(~isempty(index),'Saved layer does not contain %s.',id);
    fit=saved.reportedFits(index);
end

function fit=getFit(fits,ids,id)
    index=find(ids==string(id),1);
    assert(~isempty(index),'No free fit for %s.',id);
    fit=fits{index};
end

function value=parameterValue(fit,name)
    index=find(strcmp(fit.parameter_names,name),1);
    assert(~isempty(index),'Parameter %s not found.',name);
    value=fit.parameters(index);
end

function tf=isReliable(fit,options)
    if isfield(fit,'reliable')
        tf=fit.reliable;
        return
    end
    details=fit.likelihood_details;
    tf=fit.converged && fit.nll<options.penalty && ...
        details.max_standardized_drift < ...
        0.98*options.max_standardized_drift && ...
        details.trim_fraction<=options.max_trim_fraction;
end

function tf=hasCooperation(model,fit)
    switch model.allee_type
        case 'weak'
            a=parameterValue(fit,'a');
            index=find(strcmp(model.parameter_names,'a'),1);
            tf=a>model.lower_bounds(index)+1e-4;
        case 'strong'
            tf=parameterValue(fit,'A')>1e-6;
        case 'strong_weak'
            A=parameterValue(fit,'A');
            a=parameterValue(fit,'a');
            index=find(strcmp(model.parameter_names,'a'),1);
            tf=A>1e-6 || (abs(A)<=1e-6 && ...
                a>model.lower_bounds(index)+1e-4);
        otherwise
            tf=false;
    end
end

function region=biologicalRegion(model,fit)
    switch model.allee_type
        case 'none'
            region="no Allee factor";
        case 'weak'
            a=parameterValue(fit,'a');
            index=find(strcmp(model.parameter_names,'a'),1);
            if a<=model.lower_bounds(index)+1e-4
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
    pairs=zeros(0,2);
    original=hyperPairs(model);
    if ~isempty(original)
        i=find(free==original(1),1); j=find(free==original(2),1);
        if ~isempty(i) && ~isempty(j), pairs=[i,j]; end
    end
end

function critical=chiSquareOneCritical(confidence)
    critical=2.*erfinv(confidence).^2;
end

function weights=informationWeights(criterion)
    finite=isfinite(criterion);
    weights=zeros(size(criterion));
    if any(finite)
        delta=criterion(finite)-min(criterion(finite));
        raw=exp(-0.5.*delta);
        weights(finite)=raw./sum(raw);
    end
end

function text=parameterString(names,theta)
    pieces=cell(1,numel(theta));
    for q=1:numel(theta)
        pieces{q}=sprintf('%s=%.8g',names{q},theta(q));
    end
    text=string(strjoin(pieces,', '));
end

function tf=intervalsOverlap(first,second)
    tf=max(first(1),second(1))<=min(first(2),second(2));
end

function profile=emptyGammaProfile()
    profile=struct('model_id',"",'gamma_hat',NaN,'ci_low',NaN, ...
        'ci_high',NaN,'confidence',NaN,'critical_LR',NaN, ...
        'at_lower_bound',false,'at_upper_bound',false, ...
        'reliable',false,'status',"",'grid',[],'nll',[], ...
        'likelihood_ratio',[],'parameters',[],'exitflag',[], ...
        'best_nll',Inf,'best_parameters',[],'baseline_nll',Inf);
end

function options=layer3Defaults(user)
    options=struct();
    options.seed=20260731;
    options.free_n_starts=12;
    options.max_iterations=1400;
    options.max_function_evaluations=14000;
    options.profile_points=13;
    options.profile_start_count=6;
    options.profile_optimizer_starts=1;
    options.profile_max_iterations=180;
    options.profile_max_evaluations=1800;
    options.profile_confidence=0.95;
    options.ait_order=2;
    options.zero_policy='exclude';
    options.state_floor=0.5;
    options.max_trim_fraction=0.01;
    options.max_standardized_drift=1;
    options.ordering_gap=1e-8;
    options.penalty=1e100;
    options.reuse_saved_results=false;
    options.reuse_freefit_checkpoint=true;
    names=fieldnames(user);
    for q=1:numel(names), options.(names{q})=user.(names{q}); end
    validateattributes(options.profile_points,{'numeric'}, ...
        {'scalar','integer','>=',9});
    validateattributes(options.profile_confidence,{'numeric'}, ...
        {'scalar','>',0,'<',1});
end

function fitOptions=commonFitOptions(options)
    fitOptions=struct();
    fitOptions.likelihood='aitsahalia';
    fitOptions.ait_order=options.ait_order;
    fitOptions.n_starts=options.free_n_starts;
    fitOptions.seed=options.seed;
    fitOptions.use_fmincon=true;
    fitOptions.fallback_on_error=true;
    fitOptions.display='off';
    fitOptions.max_iterations=options.max_iterations;
    fitOptions.max_function_evaluations=options.max_function_evaluations;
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

function results=assembleResults(saved,matFile,csvFile,figureFiles)
    results=struct();
    results.primary_model_ids=saved.primaryIDs;
    results.robustness_model_ids=saved.robustnessIDs;
    results.free_fits=saved.freeFits;
    results.free_summary=saved.freeSummary;
    results.gamma_profiles=saved.gammaProfiles;
    results.case_summary=saved.caseSummary;
    results.gamma_tests=saved.gammaTests;
    results.gamma_summary=saved.gammaSummary;
    results.gamma_selection=saved.gammaSelection;
    results.robustness_summary=saved.robustnessSummary;
    results.cooperation_conclusion=saved.cooperationConclusion;
    results.noise_diagnostic=saved.noiseDiagnostic;
    results.options=saved.options;
    results.provenance=saved.provenance;
    results.files=struct('mat',matFile,'csv',csvFile, ...
        'figures',{figureFiles});
end
