%% run_data_explore.m
% Phase 2, Prompt 2: full BT-474 data layer and model-free diagnostics.
%
% Reads only ../Raw_Dataset/BT474_dataset.mat. Writes only inside Phase 2:
%   data/processed/bt474_clean.mat
%   data/processed/bt474_clean.csv
%   figures/exploratory/*.png and *.pdf

clear; clc; close all;

%% Explicit Phase 2 paths (never add the project root or Phase 1)
thisDir = fileparts(mfilename('fullpath'));
phase2Root = fullfile(thisDir, '..', '..');
projectRoot = fullfile(phase2Root, '..');
dataUtilsDir = fullfile(phase2Root, 'code', 'data_utils');
processedDir = fullfile(phase2Root, 'data', 'processed');
figureDir = fullfile(phase2Root, 'figures', 'exploratory');
docsDir = fullfile(phase2Root, 'docs');
addpath(dataUtilsDir);

if ~isfolder(processedDir), mkdir(processedDir); end
if ~isfolder(figureDir), mkdir(figureDir); end
if ~isfolder(docsDir), mkdir(docsDir); end

sourceMat = fullfile(phase2Root, 'data', 'raw', 'BT474_dataset.mat');
if ~isfile(sourceMat)   % original project layout
    sourceMat = fullfile(projectRoot, 'Raw_Dataset', 'BT474_dataset.mat');
end

%% Reproducible analysis settings
opts = struct();
opts.dt = 4;
opts.log_floor = 0.5;
opts.n_density_bins = 14;
opts.min_transitions_per_bin = 40;
opts.n_bootstrap = 1000;
opts.bootstrap_seed = 20260720;
opts.johnson_N0 = [2 4 10];

%% Load, validate, clean, and convert to a tidy native-time table
raw = loadBT474Data(sourceMat, []);
clean = cleanBT474Data(raw, opts);
tbl = makeTrajectoryTable(raw, opts.log_floor);
groupsByN0 = splitByInitialCondition(raw);

assert(raw.n_selected == 357, 'Expected 357 usable wells.');
assert(isequal(raw.N0_list, 1:18), 'Expected N0 values 1:18.');
assert(height(tbl) == 30913, 'Expected 30,913 native observations.');
assert(numel(groupsByN0) == 18, 'Expected 18 initial-condition groups.');
assert(clean.qc.n_zero_points == 109, 'Expected 109 observed zero points.');
assert(clean.qc.n_extinction_wells_ever_zero == 8, ...
    'Expected eight wells that are ever observed at zero.');

%% Build genuine within-well one-step transitions
transitions = buildTransitions(tbl);
assert(all(abs(transitions.dt_hours - opts.dt) < 1e-10), ...
    'The model-free diagnostics assume the verified common 4-hour interval.');

positiveDensity = transitions.x_from(transitions.x_from > 0);
densityEdges = exp(linspace(log(min(positiveDensity)), ...
    log(max(positiveDensity) + 1), opts.n_density_bins + 1));
densityEdges(1) = min(positiveDensity);
densityEdges(end) = max(positiveDensity) + 1;

fullDiagnostic = computeBinnedDiagnostics(transitions, densityEdges, ...
    opts.min_transitions_per_bin, opts.n_bootstrap, opts.bootstrap_seed);

johnsonMask = ismember(transitions.initial_condition, opts.johnson_N0);
johnsonTransitions = subsetTransitions(transitions, johnsonMask);
johnsonDiagnostic = computeBinnedDiagnostics(johnsonTransitions, densityEdges, ...
    opts.min_transitions_per_bin, opts.n_bootstrap, opts.bootstrap_seed + 1);

diagnostics = struct();
diagnostics.definition = [ ...
    "Per-capita increment = (X_{t+dt}-X_t)/(X_t*dt), conditioning on X_t>0."; ...
    "Noise variance = within-density-bin variance of drift-centered delta X."; ...
    "All dt are 4 h, so division by dt changes the noise intercept, not its slope."; ...
    "Confidence intervals use a nonparametric trajectory-level bootstrap."; ...
    "Transitions into zero are retained; transitions starting at zero are excluded." ...
    ];
diagnostics.density_edges = densityEdges;
diagnostics.full = fullDiagnostic;
diagnostics.johnson_subset = johnsonDiagnostic;
diagnostics.comparison = table( ...
    [numel(unique(transitions.trajectory_id)); ...
     numel(unique(johnsonTransitions.trajectory_id))], ...
    [numel(transitions.x_from); numel(johnsonTransitions.x_from)], ...
    [min(transitions.x_from); min(johnsonTransitions.x_from)], ...
    [max(transitions.x_from); max(johnsonTransitions.x_from)], ...
    [fullDiagnostic.noise_slope; johnsonDiagnostic.noise_slope], ...
    [fullDiagnostic.noise_slope_CI(1); johnsonDiagnostic.noise_slope_CI(1)], ...
    [fullDiagnostic.noise_slope_CI(2); johnsonDiagnostic.noise_slope_CI(2)], ...
    [fullDiagnostic.gamma_preview; johnsonDiagnostic.gamma_preview], ...
    'VariableNames', {'n_wells','n_transitions','density_min','density_max', ...
    'noise_slope','noise_slope_CI_low','noise_slope_CI_high','gamma_preview'}, ...
    'RowNames', {'full_N0_1_to_18','johnson_N0_2_4_10'});

fprintf('\n=== MODEL-FREE DIAGNOSTIC COMPARISON ===\n');
disp(diagnostics.comparison);
fprintf('Full-data noise slope = %.4f (trajectory-bootstrap 95%% CI %.4f, %.4f)\n', ...
    fullDiagnostic.noise_slope, fullDiagnostic.noise_slope_CI(1), ...
    fullDiagnostic.noise_slope_CI(2));
fprintf('Johnson-subset slope = %.4f (trajectory-bootstrap 95%% CI %.4f, %.4f)\n', ...
    johnsonDiagnostic.noise_slope, johnsonDiagnostic.noise_slope_CI(1), ...
    johnsonDiagnostic.noise_slope_CI(2));
fprintf(['These slopes are exploratory previews of 2*gamma, not Layer-3 ', ...
    'estimates; binning, drift approximation, serial dependence, and ', ...
    'measurement error remain relevant.\n']);

%% Save processed data with complete provenance
meta = struct();
meta.created = datetime('now', 'TimeZone', 'local');
meta.matlab_version = version;
meta.source_file = raw.source_file;
meta.source_bytes = raw.source_bytes;
meta.source_modified = raw.source_modified;
meta.N0_list = raw.N0_list;
meta.options = opts;
meta.assumptions = [ ...
    "A valid well has finite positive integer N0 and badfit~=1."; ...
    "Raw observations and native times are preserved without imputation."; ...
    "Ever observed zero is the operational extinction-event flag for Prompt 2."; ...
    "Source dieoff is retained separately because it undercounts zero trajectories."; ...
    "A 0.5-cell floor is used only for logarithms."; ...
    "The common grid is used only for summaries and exploratory plots." ...
    ];

matOutput = fullfile(processedDir, 'bt474_clean.mat');
csvOutput = fullfile(processedDir, 'bt474_clean.csv');
summaryByN0 = clean.summary_by_N0;
save(matOutput, 'raw', 'clean', 'tbl', 'summaryByN0', ...
    'transitions', 'diagnostics', 'meta', '-v7.3');
writetable(tbl, csvOutput);
fprintf('\nSaved %s\nSaved %s\n', matOutput, csvOutput);

%% Exploratory figure 1: all native trajectories, colored by N0
N0_list = clean.summary_by_N0.initial_condition.';
cmap = turbo(numel(N0_list));
f = figure('Visible','off','Color','w','Position',[80 80 1050 650]);
hold on;
for i = 1:numel(raw.traj)
    N0v = double(raw.traj(i).N0);
    c = cmap(N0v,:);
    c = 0.62*c + 0.38*[1 1 1];
    plot(raw.traj(i).time, raw.traj(i).cellnum, '-', ...
        'Color', c, 'LineWidth', 0.55);
end
xlabel('Time (hours)'); ylabel('Cell count X(t)');
title('BT-474 native trajectories: all 357 usable wells');
grid on; box on; xlim([0 clean.qc.native_end_time_max]);
ylim([0 1.03*max(tbl.cell_count)]);
colormap(cmap); clim([0.5 18.5]);
cb = colorbar; cb.Label.String = 'Initial cell number N_0';
cb.Ticks = 1:18;
exportFigure(f, figureDir, 'bt474_raw_trajectories_full');

%% Exploratory figure 2: mean and standard deviation on the common grid
f = figure('Visible','off','Color','w','Position',[80 80 1250 520]);
tiledlayout(1,2,'TileSpacing','compact','Padding','compact');
nexttile; hold on;
for g = 1:numel(clean.groups)
    plot(clean.common_time, clean.groups(g).mean_count, ...
        'Color', cmap(g,:), 'LineWidth', 1.5);
end
xlabel('Time (hours)'); ylabel('Mean cell count');
title('Mean by initial condition'); grid on; box on;
colormap(cmap); clim([0.5 18.5]);
cb = colorbar; cb.Label.String = 'N_0'; cb.Ticks = 1:18;
nexttile; hold on;
for g = 1:numel(clean.groups)
    plot(clean.common_time, clean.groups(g).std_count, ...
        'Color', cmap(g,:), 'LineWidth', 1.5);
end
xlabel('Time (hours)'); ylabel('Standard deviation of cell count');
title('Standard deviation by initial condition'); grid on; box on;
colormap(cmap); clim([0.5 18.5]);
cb = colorbar; cb.Label.String = 'N_0'; cb.Ticks = 1:18;
sgtitle('BT-474 summaries on the common 0:4:324 h grid');
exportFigure(f, figureDir, 'bt474_mean_std_by_N0');

%% Exploratory figure 3: log-normalized growth with explicit half-cell floor
f = figure('Visible','off','Color','w','Position',[80 80 850 600]);
hold on;
for g = 1:numel(clean.groups)
    plot(clean.common_time, clean.groups(g).mean_log_normalized, ...
        'Color', cmap(g,:), 'LineWidth', 1.5);
end
xlabel('Time (hours)'); ylabel('Mean log(max(X,0.5)/N_0)');
title(sprintf('Normalized growth by N_0 (log floor affects %d native zeros)', ...
    clean.qc.n_log_floor_affected_native));
grid on; box on; colormap(cmap); clim([0.5 18.5]);
cb = colorbar; cb.Label.String = 'N_0'; cb.Ticks = 1:18;
exportFigure(f, figureDir, 'bt474_log_normalized_by_N0');

%% Diagnostic figure 4: per-capita growth versus density
f = figure('Visible','off','Color','w','Position',[80 80 900 620]);
hold on;
plotGrowthDiagnostic(fullDiagnostic, [0.05 0.35 0.75], 'o', ...
    'Full data: N_0=1,...,18');
plotGrowthDiagnostic(johnsonDiagnostic, [0.85 0.25 0.12], 's', ...
    'Johnson subset: N_0=2,4,10');
yline(0,'k:','HandleVisibility','off');
set(gca,'XScale','log');
xlabel('Conditioning cell count X_t');
ylabel('Mean per-capita increment (h^{-1})');
title('Model-free per-capita growth versus density');
legend('Location','best'); grid on; box on;
exportFigure(f, figureDir, 'per_capita_growth_vs_density');

%% Diagnostic figure 5: log variance versus log density
f = figure('Visible','off','Color','w','Position',[80 80 900 620]);
hold on;
plotNoiseDiagnostic(fullDiagnostic, [0.05 0.35 0.75], 'o', ...
    sprintf('Full: slope %.2f [%.2f, %.2f]', fullDiagnostic.noise_slope, ...
    fullDiagnostic.noise_slope_CI(1), fullDiagnostic.noise_slope_CI(2)));
plotNoiseDiagnostic(johnsonDiagnostic, [0.85 0.25 0.12], 's', ...
    sprintf('N_0=2,4,10: slope %.2f [%.2f, %.2f]', ...
    johnsonDiagnostic.noise_slope, johnsonDiagnostic.noise_slope_CI(1), ...
    johnsonDiagnostic.noise_slope_CI(2)));
xlabel('log conditioning cell count');
ylabel('log Var(\DeltaX | density bin)');
title('Noise-scaling diagnostic (trajectory-bootstrap 95% CI)');
legend('Location','best'); grid on; box on;
exportFigure(f, figureDir, 'noise_scaling_diagnostic');

fprintf('\n[run_data_explore] Complete. Figures: %s\n', figureDir);

%% ======================================================================
function trans = buildTransitions(tbl)
%BUILDTRANSITIONS Construct consecutive native-time transitions within wells.
    ids = unique(tbl.trajectory_id).';
    trajectory_id = [];
    initial_condition = [];
    time_from_hours = [];
    dt_hours = [];
    x_from = [];
    x_to = [];
    delta_x = [];
    per_capita_increment = [];
    transition_to_zero = [];
    nFromZeroDropped = 0;

    for id = ids
        z = tbl(tbl.trajectory_id == id,:);
        z = sortrows(z, 'time_hours');
        xf = double(z.cell_count(1:end-1));
        xt = double(z.cell_count(2:end));
        tt = double(z.time_hours(1:end-1));
        dt = diff(double(z.time_hours));
        keep = isfinite(xf) & isfinite(xt) & isfinite(dt) & dt > 0 & xf > 0;
        nFromZeroDropped = nFromZeroDropped + sum(~keep & xf == 0);
        nKeep = sum(keep);

        trajectory_id = [trajectory_id; repmat(id,nKeep,1)]; %#ok<AGROW>
        initial_condition = [initial_condition; ...
            repmat(double(z.initial_condition(1)),nKeep,1)]; %#ok<AGROW>
        time_from_hours = [time_from_hours; tt(keep)]; %#ok<AGROW>
        dt_hours = [dt_hours; dt(keep)]; %#ok<AGROW>
        x_from = [x_from; xf(keep)]; %#ok<AGROW>
        x_to = [x_to; xt(keep)]; %#ok<AGROW>
        dx = xt(keep) - xf(keep);
        delta_x = [delta_x; dx]; %#ok<AGROW>
        per_capita_increment = [per_capita_increment; ...
            dx ./ (xf(keep).*dt(keep))]; %#ok<AGROW>
        transition_to_zero = [transition_to_zero; xt(keep)==0]; %#ok<AGROW>
    end

    trans = struct('trajectory_id',trajectory_id, ...
        'initial_condition',initial_condition, ...
        'time_from_hours',time_from_hours, 'dt_hours',dt_hours, ...
        'x_from',x_from, 'x_to',x_to, 'delta_x',delta_x, ...
        'per_capita_increment',per_capita_increment, ...
        'transition_to_zero',logical(transition_to_zero), ...
        'n_from_zero_dropped',nFromZeroDropped);
end

function out = subsetTransitions(trans, mask)
%SUBSETTRANSITIONS Apply a logical row mask to transition-vector fields.
    fields = fieldnames(trans);
    out = struct();
    for i = 1:numel(fields)
        value = trans.(fields{i});
        if isvector(value) && numel(value) == numel(mask)
            out.(fields{i}) = value(mask);
        else
            out.(fields{i}) = value;
        end
    end
end

function diagnostic = computeBinnedDiagnostics(trans, edges, minPerBin, B, seed)
%COMPUTEBINNEDDIAGNOSTICS Binned drift/noise summaries and clustered bootstrap.
    ids = unique(trans.trajectory_id);
    [~, trajectoryMap] = ismember(trans.trajectory_id, ids);
    nTraj = numel(ids);
    unitWeights = ones(numel(trans.x_from),1);
    base = weightedBinStats(trans, edges, minPerBin, unitWeights);

    nBins = height(base.table);
    growthBootstrap = nan(B,nBins);
    slopeBootstrap = nan(B,1);
    rng(seed, 'twister');
    for b = 1:B
        sampled = randi(nTraj,nTraj,1);
        frequency = accumarray(sampled,1,[nTraj 1]);
        transitionWeights = frequency(trajectoryMap);
        boot = weightedBinStats(trans, edges, minPerBin, transitionWeights);
        growthBootstrap(b,:) = boot.table.per_capita_growth.';
        slopeBootstrap(b) = boot.slope;
    end

    growthLow = columnPercentile(growthBootstrap, 2.5).';
    growthHigh = columnPercentile(growthBootstrap, 97.5).';
    slopeCI = [finitePercentile(slopeBootstrap,2.5), ...
        finitePercentile(slopeBootstrap,97.5)];

    T = base.table;
    T.per_capita_CI_low = growthLow;
    T.per_capita_CI_high = growthHigh;

    diagnostic = struct();
    diagnostic.bin_table = T;
    diagnostic.noise_intercept = base.intercept;
    diagnostic.noise_slope = base.slope;
    diagnostic.noise_slope_CI = slopeCI;
    diagnostic.gamma_preview = base.slope/2;
    diagnostic.gamma_preview_CI = slopeCI/2;
    diagnostic.bootstrap_slope_samples = slopeBootstrap;
    diagnostic.n_bootstrap = B;
    diagnostic.bootstrap_seed = seed;
    diagnostic.min_transitions_per_bin = minPerBin;
    diagnostic.n_trajectories = nTraj;
    diagnostic.n_transitions = numel(trans.x_from);
end

function stats = weightedBinStats(trans, edges, minPerBin, weights)
%WEIGHTEDBINSTATS Frequency-weighted bin summaries and log-variance slope.
    nBins = numel(edges)-1;
    bin = discretize(trans.x_from, edges);
    bin_index = (1:nBins).';
    density_lower = edges(1:end-1).';
    density_upper = edges(2:end).';
    density_center = nan(nBins,1);
    n_transitions = zeros(nBins,1);
    n_wells = zeros(nBins,1);
    per_capita_growth = nan(nBins,1);
    noise_variance = nan(nBins,1);

    for j = 1:nBins
        idx = (bin == j) & weights > 0;
        w = weights(idx);
        if isempty(w), continue; end
        x = trans.x_from(idx);
        pc = trans.per_capita_increment(idx);
        dx = trans.delta_x(idx);
        sumW = sum(w);
        n_transitions(j) = sumW;
        n_wells(j) = numel(unique(trans.trajectory_id(idx)));
        density_center(j) = exp(sum(w.*log(x))/sumW);
        per_capita_growth(j) = sum(w.*pc)/sumW;
        meanDx = sum(w.*dx)/sumW;
        if sumW > 1
            noise_variance(j) = sum(w.*((dx-meanDx).^2))/(sumW-1);
        end
    end

    valid = n_transitions >= minPerBin & isfinite(density_center) & ...
        isfinite(noise_variance) & noise_variance > 0;
    if sum(valid) >= 3
        lx = log(density_center(valid));
        ly = log(noise_variance(valid));
        regressionWeights = max(n_transitions(valid)-1,1);
        A = [ones(numel(lx),1), lx];
        beta = (A'*(regressionWeights.*A)) \ ...
            (A'*(regressionWeights.*ly));
        intercept = beta(1);
        slope = beta(2);
    else
        intercept = NaN;
        slope = NaN;
    end

    stats = struct();
    stats.table = table(bin_index, density_lower, density_upper, density_center, ...
        n_transitions, n_wells, per_capita_growth, noise_variance, valid);
    stats.intercept = intercept;
    stats.slope = slope;
end

function q = columnPercentile(X, p)
%COLUMNPERCENTILE Percentile by column, ignoring non-finite values.
    q = nan(1,size(X,2));
    for j = 1:size(X,2)
        q(j) = finitePercentile(X(:,j),p);
    end
end

function q = finitePercentile(x, p)
%FINITEPERCENTILE Linear-interpolated percentile without toolbox dependency.
    x = sort(x(isfinite(x)));
    if isempty(x), q = NaN; return; end
    if numel(x) == 1, q = x; return; end
    position = 1 + (numel(x)-1)*(p/100);
    lower = floor(position);
    upper = ceil(position);
    fraction = position-lower;
    q = x(lower)*(1-fraction) + x(upper)*fraction;
end

function plotGrowthDiagnostic(diagnostic, color, marker, label)
%PLOTGROWTHDIAGNOSTIC Plot binned mean and trajectory-bootstrap interval.
    T = diagnostic.bin_table;
    valid = T.valid & isfinite(T.per_capita_CI_low) & ...
        isfinite(T.per_capita_CI_high);
    lowerError = T.per_capita_growth(valid)-T.per_capita_CI_low(valid);
    upperError = T.per_capita_CI_high(valid)-T.per_capita_growth(valid);
    errorbar(T.density_center(valid),T.per_capita_growth(valid), ...
        lowerError,upperError,[marker '-'],'Color',color, ...
        'MarkerFaceColor',color,'LineWidth',1.35,'MarkerSize',6, ...
        'DisplayName',label,'CapSize',4);
end

function plotNoiseDiagnostic(diagnostic, color, marker, label)
%PLOTNOISEDIAGNOSTIC Plot log-bin variances and fitted weighted regression.
    T = diagnostic.bin_table;
    valid = T.valid;
    lx = log(T.density_center(valid));
    ly = log(T.noise_variance(valid));
    plot(lx,ly,marker,'Color',color,'MarkerFaceColor',color, ...
        'MarkerSize',7,'HandleVisibility','off');
    xx = linspace(min(lx),max(lx),100);
    yy = diagnostic.noise_intercept + diagnostic.noise_slope*xx;
    plot(xx,yy,'-','Color',color,'LineWidth',2,'DisplayName',label);
end

function exportFigure(f, folder, stem)
%EXPORTFIGURE Apply common typography and export PNG plus vector PDF.
    set(findall(f,'-property','FontSize'),'FontSize',11);
    exportgraphics(f,fullfile(folder,[stem '.png']),'Resolution',250);
    exportgraphics(f,fullfile(folder,[stem '.pdf']),'ContentType','vector');
    close(f);
end
