function results = run_layer2_demographic(userOptions)
%RUN_LAYER2_DEMOGRAPHIC Fit all ten drifts with sigma(x)=tau*sqrt(x).
%
%   RESULTS = RUN_LAYER2_DEMOGRAPHIC()
%   RESULTS = RUN_LAYER2_DEMOGRAPHIC(USEROPTIONS)
%
% Phase 2, Prompt 8. Layer 2 fixes gamma=1/2 and repeats exactly the
% Layer-1 fitting, profile-likelihood, nested-ladder, and validity protocol.
% It then compares the two fixed-noise layers model by model and records a
% structured benchmark against Johnson et al. (PLOS Biology, 2019).
%
% The shared fixed-gamma engine is run_layer1_environmental. Its public
% default remains Layer 1; the private analysis_layer option used here keeps
% numerical settings and scientific safeguards identical across layers.
%
% Outputs:
%   outputs/layer2_fit_summary.mat
%   outputs/layer2_fit_summary.csv
%   figures/layer2/*.png
%   figures/layer2/*.pdf
%
% The MAT file also contains layerComparison, cStability,
% comparisonConclusion, johnsonComparison, and layer3Union. The reported
% transition-density approximation remains conditional on the synthetic
% validation and goodness-of-fit analyses required by later prompts.

    if nargin < 1 || isempty(userOptions), userOptions=struct(); end
    userOptions.analysis_layer='layer2';
    if ~isfield(userOptions,'seed'), userOptions.seed=20260730; end

    thisDir=fileparts(mfilename('fullpath'));
    phase2Root=fullfile(thisDir,'..','..');
    outputDir=fullfile(phase2Root,'outputs');
    figureDir=fullfile(phase2Root,'figures','layer2');
    layer1File=fullfile(outputDir,'layer1_fit_summary.mat');
    layer2File=fullfile(outputDir,'layer2_fit_summary.mat');

    assert(isfile(layer1File), ...
        'run_layer2_demographic:missingLayer1', ...
        ['Layer 1 must be completed first. Expected %s so that the ', ...
        'fixed-noise comparison uses the frozen reported results.'], ...
        layer1File);

% Run the common ten-model protocol at fixed gamma=1/2.
    results=run_layer1_environmental(userOptions);
    assert(all(abs([results.models.fixed_gamma]-0.5)<eps), ...
        'run_layer2_demographic:gamma', ...
        'Layer 2 registry did not fix gamma at 1/2.');

% Compare against the saved, completed Layer-1 result rather than rerunning it.
    layer1=load(layer1File,'reportedSummary','bestStructures', ...
        'provenance','options');
    layerComparison=compareFixedNoiseLayers( ...
        layer1.reportedSummary,results.reported_summary);
    cStability=compareCrowdingEstimates(layerComparison);
    comparisonConclusion=summarizeComparison( ...
        layer1.reportedSummary,results.reported_summary, ...
        layer1.bestStructures,results.best_structures,cStability);
    johnsonComparison=makeJohnsonComparison( ...
        results.reported_summary,results.best_structures, ...
        comparisonConclusion);
    bestStructureRecord=makeBestStructureRecord( ...
        results.reported_summary,results.best_structures);
    layer3Union=makeLayer3Union( ...
        layer1.bestStructures,results.best_structures);

% The fourth figure is the direct Layer-1/Layer-2 sensitivity comparison.
    comparisonFiles=makeComparisonFigure( ...
        layerComparison,cStability,figureDir);
    results.files.figures=[results.files.figures,comparisonFiles];
    results.layer_comparison=layerComparison;
    results.c_stability=cStability;
    results.comparison_conclusion=comparisonConclusion;
    results.johnson_comparison=johnsonComparison;
    results.best_structure_record=bestStructureRecord;
    results.layer3_union=layer3Union;

% Append comparison records without changing the primary reported CSV schema.
    save(layer2File,'layerComparison','cStability', ...
        'comparisonConclusion','johnsonComparison','bestStructureRecord', ...
        'layer3Union','-append');

    fprintf('\n--- Layer 1 versus Layer 2 ---\n');
    fprintf('Numerical winners: %s versus %s; same=%d\n', ...
        comparisonConclusion.layer1_numerical_winner, ...
        comparisonConclusion.layer2_numerical_winner, ...
        comparisonConclusion.same_numerical_winner);
    fprintf('Validity-qualified support: {%s} versus {%s}; same=%d\n', ...
        comparisonConclusion.layer1_validity_support, ...
        comparisonConclusion.layer2_validity_support, ...
        comparisonConclusion.same_validity_support);
    fprintf('Johnson weak-Allee conclusion reproduced under the prespecified ');
    fprintf('criterion: %d\n',comparisonConclusion.johnson_reproduced);
    fprintf('Layer-3 union carried forward: %s\n', ...
        strjoin(cellstr(layer3Union.candidate_model_ids),', '));
end

function comparison = compareFixedNoiseLayers(layer1,layer2)
    assert(height(layer1)==10 && height(layer2)==10);
    ids=string(layer1.model_id);
    [tf,index2]=ismember(ids,string(layer2.model_id));
    assert(all(tf),'Layer summaries do not contain the same model IDs.');

    comparison=table();
    comparison.model_id=ids;
    comparison.model_name=string(layer1.model_name);
    comparison.growth_type=string(layer1.growth_type);
    comparison.allee_type=string(layer1.allee_type);
    comparison.layer1_rank_AICc=layer1.rank_AICc;
    comparison.layer2_rank_AICc=layer2.rank_AICc(index2);
    comparison.layer1_AICc=layer1.AICc;
    comparison.layer2_AICc=layer2.AICc(index2);
    comparison.layer1_delta_AICc=layer1.delta_AICc;
    comparison.layer2_delta_AICc=layer2.delta_AICc(index2);
    comparison.layer1_AICc_weight=layer1.AICc_weight;
    comparison.layer2_AICc_weight=layer2.AICc_weight(index2);
    comparison.layer1_BIC=layer1.BIC;
    comparison.layer2_BIC=layer2.BIC(index2);
    comparison.layer1_c=layer1.c;
    comparison.layer2_c=layer2.c(index2);
    comparison.layer1_c_CI_low=layer1.c_CI_low;
    comparison.layer1_c_CI_high=layer1.c_CI_high;
    comparison.layer2_c_CI_low=layer2.c_CI_low(index2);
    comparison.layer2_c_CI_high=layer2.c_CI_high(index2);
    comparison.layer1_crowding_detectable=layer1.crowding_detectable;
    comparison.layer2_crowding_detectable= ...
        layer2.crowding_detectable(index2);
    comparison.layer1_biological_region= ...
        string(layer1.biological_region);
    comparison.layer2_biological_region= ...
        string(layer2.biological_region(index2));
    comparison.layer1_reliable=layer1.reported_fit_reliable;
    comparison.layer2_reliable=layer2.reported_fit_reliable(index2);
    comparison=sortrows(comparison,'model_id');
end

function stability = compareCrowdingEstimates(comparison)
    rows=comparison.growth_type=="logistic";
    source=comparison(rows,:);
    n=height(source);
    stability=table();
    stability.model_id=source.model_id;
    stability.allee_type=source.allee_type;
    stability.c_layer1=source.layer1_c;
    stability.c_layer2=source.layer2_c;
    stability.c_CI_low_layer1=source.layer1_c_CI_low;
    stability.c_CI_high_layer1=source.layer1_c_CI_high;
    stability.c_CI_low_layer2=source.layer2_c_CI_low;
    stability.c_CI_high_layer2=source.layer2_c_CI_high;
    stability.layer1_detectable=source.layer1_crowding_detectable;
    stability.layer2_detectable=source.layer2_crowding_detectable;
    stability.both_profiles_reliable= ...
        source.layer1_reliable & source.layer2_reliable & ...
        isfinite(source.layer1_c_CI_low) & ...
        isfinite(source.layer2_c_CI_low);
    stability.absolute_change=source.layer2_c-source.layer1_c;
    stability.relative_change=nan(n,1);
    scale=max(abs(source.layer1_c),abs(source.layer2_c));
    valid=isfinite(scale) & scale>0;
    stability.relative_change(valid)= ...
        stability.absolute_change(valid)./scale(valid);

% Interval overlap is a descriptive stability check, not an equivalence test.
    stability.profile_intervals_overlap=false(n,1);
    for q=1:n
        endpoints=[source.layer1_c_CI_low(q), ...
            source.layer1_c_CI_high(q),source.layer2_c_CI_low(q), ...
            source.layer2_c_CI_high(q)];
        if all(~isnan(endpoints))
            stability.profile_intervals_overlap(q)= ...
                max(endpoints([1,3])) <= min(endpoints([2,4]));
        end
    end
end

function conclusion = summarizeComparison( ...
    layer1,layer2,best1,best2,cStability)
    [~,i1]=min(layer1.AICc);
    [~,i2]=min(layer2.AICc);
    support1=sort(string(best1.best_supported(:)));
    support2=sort(string(best2.best_supported(:)));

    conclusion=struct();
    conclusion.layer1_numerical_winner=char(string(layer1.model_id(i1)));
    conclusion.layer2_numerical_winner=char(string(layer2.model_id(i2)));
    conclusion.same_numerical_winner= ...
        strcmp(conclusion.layer1_numerical_winner, ...
        conclusion.layer2_numerical_winner);
    conclusion.layer1_winner_region=char(string( ...
        layer1.biological_region(i1)));
    conclusion.layer2_winner_region=char(string( ...
        layer2.biological_region(i2)));
    conclusion.same_winner_biological_region=strcmp( ...
        conclusion.layer1_winner_region, ...
        conclusion.layer2_winner_region);
    conclusion.layer1_validity_support=char(strjoin(support1,', '));
    conclusion.layer2_validity_support=char(strjoin(support2,', '));
    conclusion.same_validity_support=isequal(support1,support2);
    conclusion.c_all_intervals_overlap= ...
        all(cStability.profile_intervals_overlap( ...
        cStability.both_profiles_reliable));
    conclusion.n_reliable_c_comparisons= ...
        nnz(cStability.both_profiles_reliable);

% Reproduction is defined before inspecting the numerical answer: at least
% one validity-qualified Layer-2 model must have a weak-only Allee drift.
    supportedRows=ismember(string(layer2.model_id),support2);
    weakRows=string(layer2.allee_type)=="weak";
    conclusion.johnson_reproduced=any(supportedRows & weakRows);
    conclusion.johnson_reproduction_rule=[ ...
        'At least one validity-qualified Layer-2 supported model must have ', ...
        'allee_type=weak. Strong-weak and singular-limit fits do not count.'];
    conclusion.interpretation_guard=[ ...
        'Agreement concerns the low-density drift shape only. This diffusion ', ...
        'does not identify separate birth and death rate functions.'];
end

function record = makeBestStructureRecord(summary,best)
    numericalID=string(best.numerical_best);
    numericalRow=find(string(summary.model_id)==numericalID,1);
    reliableRows=find(summary.reported_fit_reliable);
    record=struct();
    record.formal_numerical_best=numericalID;
    record.formal_numerical_region= ...
        string(summary.biological_region(numericalRow));
    record.formal_numerical_reliable= ...
        summary.reported_fit_reliable(numericalRow);
    record.formal_delta_AICc_set=string(best.numerical_support(:));
    record.validity_qualified_fallback=string(best.best_supported(:));
    record.no_allee_comparator=string(best.no_allee_comparator);
    if isempty(reliableRows)
        record.best_reliable_delta_AICc=NaN;
    else
        record.best_reliable_delta_AICc= ...
            min(summary.delta_AICc(reliableRows));
    end
    if record.formal_numerical_reliable
        record.scientific_status="selected";
    elseif record.best_reliable_delta_AICc<=6
        record.scientific_status= ...
            "validity-qualified alternative remains competitively supported";
    else
        record.scientific_status= ...
            "indeterminate: formal leaders fail the likelihood-validity guard; "+ ...
            "the validity-qualified fallback is not information-criterion competitive";
    end
    record.note= ...
        "The fallback is retained for Layer 3 sensitivity, not declared a "+ ...
        "biologically supported winner when its formal delta AICc is large.";
end

function benchmark = makeJohnsonComparison(layer2,best2,conclusion)
    supported=strjoin(sort(string(best2.best_supported(:))),', ');
    [~,winnerIndex]=min(layer2.AICc);
    winner=string(layer2.model_id(winnerIndex));
    winnerRegion=string(layer2.biological_region(winnerIndex));
    verdict="Not reproduced under prespecified validity rule";
    if conclusion.johnson_reproduced
        verdict="Reproduced at the level of weak-Allee drift structure";
    end

    dimension=[ ...
        "Experimental data"; ...
        "Stochastic process"; ...
        "Noise representation"; ...
        "Fitted target"; ...
        "Candidate comparison"; ...
        "Selected result"; ...
        "Mechanistic resolution"; ...
        "Reproduction verdict"];
    johnson_2019=[ ...
        "BT-474, combined N0 = 2, 4, 10 trajectories"; ...
        "Discrete birth-death master equation"; ...
        "Demographic stochasticity from birth and death events"; ...
        "Mean and variance through moment-closure likelihood"; ...
        "Seven birth/death hypotheses"; ...
        "Weak Allee effect acting on birth"; ...
        "Separates whether density dependence acts on birth or death"; ...
        "Published benchmark"];
    this_layer=[ ...
        "BT-474, all 357 wells spanning N0 = 1,...,18"; ...
        "Continuous-state one-dimensional Ito diffusion"; ...
        "Fixed sigma(x)=tau*sqrt(x), gamma=1/2"; ...
        "All positive within-well four-hour transitions"; ...
        "Ten drift structures in the 2 x 5 grid"; ...
        winner+"; region: "+winnerRegion+"; supported: {"+supported+"}"; ...
        "Identifies only the net drift b(x), not birth and death separately"; ...
        verdict];
    comparable=[ ...
        "Partly: same cell line, broader initial-condition design here"; ...
        "Diffusion is a continuous approximation, not the same state process"; ...
        "Yes at the demographic scaling level"; ...
        "No: transition likelihood versus moment-closure summaries"; ...
        "Partly: both include weak/strong/no-Allee alternatives"; ...
        "Comparable only after validity and nesting checks"; ...
        "No: mechanistic birth-versus-death attribution is unavailable here"; ...
        "Concerns drift structure, not the birth mechanism"];
    benchmark=table(dimension,johnson_2019,this_layer,comparable);
end

function layer3 = makeLayer3Union(best1,best2)
    candidates=unique([string(best1.layer3_input(:)); ...
        string(best2.layer3_input(:))],'stable');
    stableBoth=intersect(string(best1.best_supported(:)), ...
        string(best2.best_supported(:)),'stable');
    layer3=struct();
    layer3.candidate_model_ids=candidates;
    layer3.validity_supported_in_both=stableBoth;
    layer3.layer1_input=string(best1.layer3_input(:));
    layer3.layer2_input=string(best2.layer3_input(:));
    layer3.rule= ...
        "Union of the fixed-layer candidate sets, retaining M01 as the "+ ...
        "no-Allee comparator so estimated gamma can expose drift/noise confounding.";
end

function files = makeComparisonFigure(comparison,cStability,figureDir)
    if ~isfolder(figureDir), mkdir(figureDir); end
    ids=categorical(comparison.model_id,comparison.model_id,'Ordinal',true);
    f=figure('Visible','off','Color','w','Position',[60 60 1280 650]);
    tiledlayout(1,2,'TileSpacing','compact','Padding','compact');

    nexttile;
    values=log10(1+[comparison.layer1_delta_AICc, ...
        comparison.layer2_delta_AICc]);
    bar(ids,values,'grouped');
    yline(log10(3),':'); yline(log10(7),'--');
    ylabel('log_{10}(1 + delta AICc within layer)');
    title('Drift support under fixed noise mechanisms');
    legend({'Layer 1: gamma=1','Layer 2: gamma=1/2'}, ...
        'Location','northwest');
    grid on;

    nexttile;
    x=(1:height(cStability)).';
    errorbar(x-0.08,cStability.c_layer1, ...
        cStability.c_layer1-cStability.c_CI_low_layer1, ...
        finiteUpperError(cStability.c_CI_high_layer1, ...
        cStability.c_layer1),'o','LineWidth',1.2);
    hold on;
    errorbar(x+0.08,cStability.c_layer2, ...
        cStability.c_layer2-cStability.c_CI_low_layer2, ...
        finiteUpperError(cStability.c_CI_high_layer2, ...
        cStability.c_layer2),'s','LineWidth',1.2);
    yline(0,':');
    xticks(x); xticklabels(cStability.model_id);
    xlim([0.5,height(cStability)+0.5]);
    ylabel('c=r/K estimate and 95% profile interval');
    title('Crowding-coefficient sensitivity');
    legend({'Layer 1','Layer 2'},'Location','best');
    grid on;
    sgtitle('Fixed-noise sensitivity: identical data and fitting protocol');

    png=fullfile(figureDir,'layer1_vs_layer2.png');
    pdf=fullfile(figureDir,'layer1_vs_layer2.pdf');
    exportgraphics(f,png,'Resolution',300);
    exportgraphics(f,pdf,'ContentType','vector');
    close(f);
    files={png,pdf};
end

function upperError = finiteUpperError(upper,estimate)
    upperError=upper-estimate;
    replacement=max(abs(estimate),1e-8);
    upperError(~isfinite(upperError))=replacement(~isfinite(upperError));
    upperError=max(upperError,0);
end
