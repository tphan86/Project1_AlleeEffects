function results = run_artifact_T0(options)
%RUN_ARTIFACT_T0 Observation-error signatures in the BT-474 counts (Appendix A, T0).
%
%   results = run_artifact_T0()
%   results = run_artifact_T0(options)
%
% PURPOSE
%   Data-only diagnostics that ask whether the low-count dynamics of the
%   BT-474 wells carry signatures of counting error rather than of growth
%   biology. No growth model is fitted to the data. Every statistic is
%   computed on the observed wells (with a whole-well, N0-stratified
%   bootstrap) and on two simulated null references that contain no
%   counting error:
%
%     null_diffusion  M01 at the Layer-3 free-gamma fit (r, tau, gamma),
%                     simulated with simulateSDE (Euler-Maruyama, internal
%                     step options.dt_sim, absorbing zero) on the exact
%                     well design, then rounded to integers;
%     null_bd         exact linear birth-death process on the exact design,
%                     net rate r (M01 fit) and turnover lambda+mu estimated
%                     from the 21-50-cell increment variance.
%
%   Step 1  dips and spikes (short-lived count jumps) by origin count
%   Step 2  lag-1 covariance/correlation of within-well increments, and the
%           implied counting-error variance s^2(x) = -Cov
%   Step 3  zero-run audit and one-step dropout probability pi0(x)
%   Step 4  increment classes at x = 1, 2, 3; birth-death compatibility;
%           flicker rates
%   Step 5  calibration of the observation process, with the exact
%           birth-death null as latent process:
%             5a  method of moments: s2(x) = c0 + a x + b x^2
%             5b  legacy O1+O2 (binomial miscount + independent dropouts),
%                 simulated method of moments (SMM), kept as sensitivity
%             5c  nested model (miscount: multiplicative lognormal error
%                 sigma_m plus binomial/Poisson p_u, p_o; dropout: 2-state
%                 Markov with entry pi_e and persistence q; turnover grid).
%                 sigma_m = 0 recovers O1; q = 0 recovers O2.
%                 Three-stage SMM: miscount grid, dropout grid, refinement.
%             5d  bracketing scenarios O1-only and O1b-only, each matched
%                 to the miscount variance implied by the nested fit
%             5e  prespecified fit check (Appendix A) for every scenario;
%                 only scenarios that pass may enter the T1 decision
%             5f  revision (Appendix A.5): persistent hidden cells
%                 (Revision 1: hide rate h, cluster g, reappear rho;
%                 variant 1b: post-mitotic merging p_m, separate rho) and
%                 sparse multiplicative jitter (Revision 2: eps, with
%                 sigma_big = sigma/sqrt(eps)). Four-stage SMM; the variant
%                 with the lower distance becomes O_cal_v2.
%           Out-of-target validation statistics (T0_validation.csv) are
%           not used in the SMM target or in the fit check.
%
% OUTPUTS (Phase 2/outputs/artifact/)
%   T0_dips_spikes.csv, T0_lag1_autocorr.csv, T0_zero_runs.csv,
%   T0_pi0_by_count.csv, T0_increment_table.csv, T0_bd_check.csv,
%   T0_calibration.csv, T0_smm_grid.csv (legacy O1+O2 grid),
%   T0_smm_grid_nested.csv (only when run_nested_v1 = true),
%   T0_smm_grid_revised.csv, T0_validation.csv, T0_fitcheck.csv,
%   T0_T1_scenarios.csv, T0_settings.csv
%   Figures (PNG + PDF) in Phase 2/figures/artifact/ when make_figures=true.
%
% OPTIONS (all optional)
%   n_boot          whole-well bootstrap replicates (default 1000)
%   n_null          replicates of each null reference (default 100)
%   dt_sim          internal Euler-Maruyama step in hours (default 0.05)
%   seed            master seed (default 20261128)
%   theta_M01       [r tau gamma]; default read from layer3_gamma_summary.mat
%                   (MATLAB) or the saved values below
%   smm_reps        latent replicates per legacy SMM grid cell (default 10)
%   grid_pu, grid_po, grid_pi0, grid_turnover_factor   legacy SMM grids
%   nest_*          nested-model grids and stage settings (see applyDefaults)
%   run_legacy      also run the legacy O1+O2 calibration (default false)
%   run_nested_v1   rerun the A.3 nested search (default false: the saved
%                   O_cal v1 parameters in options.ocal_v1 are re-simulated)
%   rev_*           revision grids and stage settings (see applyDefaults)
%   make_figures    true/false (default true)
%
% Compatible with MATLAB R2020b+ and GNU Octave 8+. Uses only base
% functions plus Phase 2 simulateSDE and getModelRegistry.

    if nargin < 1 || isempty(options), options = struct(); end
    options = applyDefaults(options);

    here = fileparts(mfilename('fullpath'));
    phase2Root = fileparts(fileparts(here));
    addpath(fullfile(phase2Root,'code','models'));
    addpath(fullfile(phase2Root,'code','simulation'));
    outDir = fullfile(phase2Root,'outputs','artifact');
    figDir = fullfile(phase2Root,'figures','artifact');
    if ~exist(outDir,'dir'), mkdir(outDir); end
    if options.make_figures && ~exist(figDir,'dir'), mkdir(figDir); end

    rng(options.seed,'twister');
    t0clock = tic;

    % ------------------------------------------------------------------
    % Data
    % ------------------------------------------------------------------
    csvPath = fullfile(phase2Root,'data','processed','bt474_clean.csv');
    wells = readWells(csvPath);
    nW = numel(wells);
    N0 = [wells.N0]';
    assert(nW == 357, 'Expected 357 usable wells, found %d.', nW);
    fprintf('T0: %d wells loaded.\n', nW);

    L = layout();
    Vdata = wellMatrix({wells.y}', wells, L);
    aggData = sum(Vdata,1);
    statData = computeStats(aggData, L);

    % ------------------------------------------------------------------
    % Whole-well bootstrap stratified by N0
    % ------------------------------------------------------------------
    W = bootstrapMultiplicity(N0, options.n_boot);
    statBoot = computeStats(W*Vdata, L);
    fprintf('T0: %d whole-well bootstrap replicates done (%.1f s).\n', ...
        options.n_boot, toc(t0clock));

    % ------------------------------------------------------------------
    % Null references
    % ------------------------------------------------------------------
    theta = options.theta_M01;
    if isempty(theta), theta = readTheta(phase2Root); end
    r = theta(1);

    turnover = statData.turnover_21_50;           % lambda+mu (per hour)
    lambda = max((turnover + r)/2, r);
    mu = max(lambda - r, 0);

    nullDiff = zeros(options.n_null, L.n);
    nullBD = zeros(options.n_null, L.n);
    try
        registry = getModelRegistry('layer3','c');
        m01 = registry(strcmp({registry.model_id},'M01'));
        m01_source = 'getModelRegistry(layer3,c)';
    catch
        % Octave lacks string(); identical M01 handles, theta = [r tau gamma]
        m01.drift_handle = @(x,th) th(1).*x;
        m01.diffusion_handle = @(x,th) th(2).*max(x,0).^th(3);
        m01_source = 'inline M01 handles (registry unavailable in this environment)';
    end
    fprintf('T0: M01 handles from %s.\n', m01_source);
    for k = 1:options.n_null
        Ydiff = simulateDiffusionNull(wells, m01, theta, options.dt_sim, ...
            options.seed + k);
        Ybd = simulateBDNull(wells, lambda, mu, options.seed + 10000 + k);
        nullDiff(k,:) = aggregate(Ydiff, wells, L);
        nullBD(k,:) = aggregate(Ybd, wells, L);
    end
    statNullDiff = computeStats(nullDiff, L);
    statNullBD = computeStats(nullBD, L);
    fprintf('T0: %d replicates of each null reference done (%.1f s).\n', ...
        options.n_null, toc(t0clock));

    % ------------------------------------------------------------------
    % Step 3 zero-run table (data only)
    % ------------------------------------------------------------------
    zeroRuns = zeroRunTable(wells);

    % ------------------------------------------------------------------
    % Step 5 calibration
    % ------------------------------------------------------------------
    mom = momentCalibration(statData, statBoot, L);
    T = smmSetup(statData, statBoot);

    if options.run_legacy
        [legGrid, legBest, statLegacy] = legacyCalibration(wells, T, r, ...
            turnover, options, L);
        fprintf('T0: legacy O1+O2 SMM over %d grid cells done (%.1f s).\n', ...
            size(legGrid,1), toc(t0clock));
    else
        legGrid = []; legBest = []; statLegacy = [];
    end
    % O_cal v1 (Appendix A.3): rerun the search, or re-simulate saved values
    if options.run_nested_v1
        [nesGrid, nesBest, statNested] = nestedCalibration(wells, T, r, ...
            turnover, options, L, t0clock);
        v1par = fullPar(parOf(nesBest)); v1lm = [nesBest.lambda nesBest.mu];
    else
        nesGrid = [];
        v = options.ocal_v1;
        [l1, m1] = bdRates(v.tf*turnover, r);
        v1par = fullPar(mkPar(v.sigma_m, v.p_u, v.p_o, v.pi_e, v.q));
        v1lm = [l1 m1];
        statNested = statsUnder(wells, l1, m1, v1par, options.rev_reps_refine, ...
            options.seed + 71000, L);
    end
    % Revision 1 (hidden cells) and variant 1b (post-mitotic merging), each
    % combined with Revision 2 (sparse jitter)
    [gH, bestH, statH] = revisedCalibration(wells, T, r, turnover, options, L, t0clock, 'hidden');
    [gM, bestM, statM] = revisedCalibration(wells, T, r, turnover, options, L, t0clock, 'mitotic');
    revGrid = [gH; gM];
    if bestH.distance <= bestM.distance
        primary = bestH; statPrimary = statH; alt = bestM; statAlt = statM;
    else
        primary = bestM; statPrimary = statM; alt = bestH; statAlt = statH;
    end
    fprintf('T0: primary O_cal_v2 = %s variant (distance %.2f vs %.2f).\n', ...
        primary.mode, primary.distance, alt.distance);
    [brk, statO1only, statO1bOnly, statO0] = bracketScenarios(wells, primary, ...
        statData, options, L);
    fprintf('T0: bracketing scenarios done (%.1f s).\n', toc(t0clock));

    % scenario table: name, stats, role, eligible by design, lambda, mu, par
    scen = {'O0_rounding_only', statO0, 'baseline (reference)', 'no', primary.lambda, primary.mu, fullPar(brk.O0); ...
            'O_cal_v1_nested', statNested, 'previous primary (A.3; failed C2)', 'no', v1lm(1), v1lm(2), v1par; ...
            ['O_cal_v2_' primary.mode], statPrimary, 'primary (A.5)', 'yes', primary.lambda, primary.mu, primary.par; ...
            ['O_cal_v2_' alt.mode], statAlt, 'alternative variant (A.5)', 'no', alt.lambda, alt.mu, alt.par; ...
            'O1_only_bracket', statO1only, 'bracketing', 'no', primary.lambda, primary.mu, fullPar(brk.O1); ...
            'O1b_only_bracket', statO1bOnly, 'bracketing', 'no', primary.lambda, primary.mu, fullPar(brk.O1b)};
    if ~isempty(statLegacy)
        scen(end+1,:) = {'O1O2_legacy', statLegacy, 'old calibration (sensitivity)', 'no', ...
            legBest.lambda, legBest.mu, fullPar(parOf(legBest))};
    end
    fc = cell(size(scen,1),1);
    for k = 1:size(scen,1)
        fc{k} = fitCheck(scen{k,2}, statData, statBoot);
    end

    % ------------------------------------------------------------------
    % Write outputs
    % ------------------------------------------------------------------
    S = struct('data',statData,'boot',statBoot,'nullDiff',statNullDiff, ...
        'nullBD',statNullBD,'nested',statNested,'v2primary',statPrimary, ...
        'v2alt',statAlt,'O1only',statO1only,'O1bOnly',statO1bOnly);
    SRC = {'data','data'; 'null_diffusion','nullDiff'; 'null_bd','nullBD'; ...
           'calibrated_v1_nested','nested'; ...
           ['calibrated_v2_' primary.mode '_primary'],'v2primary'; ...
           ['calibrated_v2_' alt.mode '_alternative'],'v2alt'; ...
           'bracket_O1_only','O1only'; 'bracket_O1b_only','O1bOnly'};
    if ~isempty(statLegacy)
        S.legacy = statLegacy;
        SRC(end+1,:) = {'calibrated_legacy_O1O2','legacy'};
    end
    writeDipsSpikes(fullfile(outDir,'T0_dips_spikes.csv'), S, L, SRC);
    writeLag1(fullfile(outDir,'T0_lag1_autocorr.csv'), S, L, SRC);
    writeZeroRuns(fullfile(outDir,'T0_zero_runs.csv'), zeroRuns);
    writePi0(fullfile(outDir,'T0_pi0_by_count.csv'), S, L, SRC);
    writeIncrements(fullfile(outDir,'T0_increment_table.csv'), S, SRC);
    writeBDCheck(fullfile(outDir,'T0_bd_check.csv'), S, lambda, mu, r, SRC);
    writeCalibration(fullfile(outDir,'T0_calibration.csv'), mom, scen, brk, primary, alt);
    if ~isempty(legGrid)
        writeGrid(fullfile(outDir,'T0_smm_grid.csv'), legGrid, ...
            {'turnover_factor','turnover','lambda','mu','sigma_m','p_u','p_o','pi_e','q','distance'});
    end
    if ~isempty(nesGrid)
        writeGrid(fullfile(outDir,'T0_smm_grid_nested.csv'), nesGrid, ...
            {'stage','turnover_factor','turnover','lambda','mu','sigma_m','p_u','p_o','pi_e','q','distance'});
    end
    writeGrid(fullfile(outDir,'T0_smm_grid_revised.csv'), revGrid, ...
        {'stage','turnover_factor','turnover','lambda','mu','variant_1hidden_2mitotic', ...
         'h_or_pm','rho','g','sigma','eps','p_o','pi_e','distance'});
    writeFitCheck(fullfile(outDir,'T0_fitcheck.csv'), scen, fc);
    writeScenarios(fullfile(outDir,'T0_T1_scenarios.csv'), scen, fc);
    writeValidation(fullfile(outDir,'T0_validation.csv'), S, scen, statBoot);
    writeSettings(fullfile(outDir,'T0_settings.csv'), options, theta, ...
        lambda, mu, turnover, nW);

    if options.make_figures
        try
            makeFigures(figDir, S, L, wells, SRC);
        catch err
            warning('run_artifact_T0:figures','Figures skipped: %s', err.message);
        end
    end

    results = struct('options',options,'theta_M01',theta,'lambda',lambda, ...
        'mu',mu,'stats',S,'zeroRuns',zeroRuns,'mom',mom,'legacyGrid',legGrid, ...
        'revisedGrid',revGrid,'primary',primary,'alternative',alt, ...
        'bracket',brk,'fitCheck',{fc},'scenarios',{scen(:,[1 3 4])}, ...
        'outDir',outDir,'elapsed_s',toc(t0clock));
    fprintf('T0: finished in %.1f s. Outputs in %s\n', results.elapsed_s, outDir);
end

% =========================================================================
% Options
% =========================================================================
function o = applyDefaults(o)
    d = struct('n_boot',1000,'n_null',100,'dt_sim',0.05,'seed',20261128, ...
        'theta_M01',[],'smm_reps',10, ...
        'grid_pu',[0 0.03 0.06 0.10 0.15 0.20 0.30], ...
        'grid_po',[0 0.05 0.10 0.20 0.40], ...
        'grid_pi0',[0 0.003 0.01 0.03], ...
        'grid_turnover_factor',[0.25 0.5 1], ...
        'run_legacy',false, 'run_nested_v1',false, ...
        'ocal_v1',struct('tf',0.10,'sigma_m',0.07,'p_u',0.03,'p_o',0.05, ...
                         'pi_e',0.001,'q',0), ...
        'rev_tf',[0.05 0.10 0.15], ...
        'rev_h',[0.005 0.01 0.02 0.04], 'rev_rho',[0.2 0.35 0.5 0.75 1], ...
        'rev_g',[0 0.3 0.6], 'rev_pm',[0.1 0.2 0.4 0.6 0.8], ...
        'rev_sigma',[0.04 0.07 0.10], 'rev_eps',[1 0.5 0.25], ...
        'rev_po',[0 0.05], 'rev_pie',[0 0.001], ...
        'rev_reps_coarse',6, 'rev_topA_hidden',5, 'rev_topA_mitotic',3, ...
        'rev_topB_hidden',10, 'rev_topB_mitotic',5, 'rev_reps_refine',20, ...
        'nest_turnover_factor',[0.05 0.10 0.15 0.25 0.50], ...
        'nest_sigma',[0 0.04 0.07 0.10 0.13 0.16], ...
        'nest_pu',[0 0.03 0.06 0.10 0.15], ...
        'nest_po',[0 0.05], ...
        'nest_pie',[0 0.001 0.002 0.005 0.01], ...
        'nest_q',[0 0.5 0.8 0.9 0.95], ...
        'nest_reps_coarse',6, 'nest_top_stage1',5, ...
        'nest_refine_top',10, 'nest_reps_refine',20, ...
        'make_figures',true);
    f = fieldnames(d);
    for k = 1:numel(f)
        if ~isfield(o,f{k}) || (isempty(o.(f{k})) && ~isstruct(o.(f{k})))
            if ~strcmp(f{k},'theta_M01'), o.(f{k}) = d.(f{k}); end
        end
    end
    if ~isfield(o,'theta_M01'), o.theta_M01 = []; end
end

function theta = readTheta(phase2Root)
% M01 free-gamma Layer-3 estimate [r tau gamma]. Read from the saved MAT
% archive when possible; otherwise use the values stored there on
% 2026-07-30 (r = 0.01000944, tau = 0.20534833, gamma = 0.65498841).
    theta = [0.0100094398 0.2053483336 0.6549884105];
    f = fullfile(phase2Root,'outputs','layer3_gamma_summary.mat');
    if exist(f,'file') && exist('OCTAVE_VERSION','builtin') == 0
        try
            s = load(f,'gammaProfiles');
            ids = s.gammaProfiles.model_id;
            if iscell(ids), ids = string(ids); end
            k = find(strcmp(cellstr(ids),'M01'),1);
            p = s.gammaProfiles.best_parameters;
            if iscell(p), p = p{k}; else, p = p(k,:); end
            if numel(p) == 3, theta = p(:)'; end
        catch
        end
    end
end

% =========================================================================
% Data reading (no table toolbox needed)
% =========================================================================
function wells = readWells(csvPath)
    fid = fopen(csvPath,'r');
    assert(fid > 0, 'Cannot open %s', csvPath);
    header = fgetl(fid); %#ok<NASGU>
    C = textscan(fid,'%f %f %f %f %f %s %s %f %f %f %f %f %f %f %f %f', ...
        'Delimiter',',','EmptyValue',NaN);
    fclose(fid);
    id = C{1}; N0 = C{4}; date = C{6}; wellName = C{7};
    t = C{8}; y = C{9}; dieoff = C{16};
    ids = unique(id);
    wells = repmat(struct('id',0,'N0',0,'date','','well','','t',[],'y',[], ...
        'dieoff',0), numel(ids), 1);
    for k = 1:numel(ids)
        m = find(id == ids(k));
        [tk,ord] = sort(t(m)); m = m(ord);
        wells(k).id = ids(k);
        wells(k).N0 = N0(m(1));
        wells(k).date = date{m(1)};
        wells(k).well = wellName{m(1)};
        wells(k).t = tk(:);
        wells(k).y = y(m);
        wells(k).dieoff = max(dieoff(m));
    end
end

% =========================================================================
% Per-well sufficient statistics
% =========================================================================
function L = layout()
    L.lo = [1 2 3 4 6 11 21 51];
    L.hi = [1 2 3 5 10 20 50 Inf];
    L.labels = {'1','2','3','4-5','6-10','11-20','21-50','>50'};
    L.nb = numel(L.lo);
    nb = L.nb; p = 0;
    [L.s1, p] = block(p, 6*nb);   % triples: n, dip2, spike2, dip1, spike1, dip0
    [L.s2, p] = block(p, 7*nb);   % pairs (no zeros): n Sa Sb Saa Sbb Sab Sx
    [L.s2z, p] = block(p, 7*nb);  % pairs incl. zeros
    [L.s3, p] = block(p, 2*nb);   % frames at x, next frame zero
    [L.s4, p] = block(p, 15);     % x=1,2,3 by 5 increment classes
    [L.lg, p] = block(p, 2);      % log growth x>=21: n, sum log
    [L.to, p] = block(p, 4);      % 21-50 increments: n, Sd, Sdd, Sx
    [L.fl, p] = block(p, 4);      % flicker: n12, n121, n21, n212
    [L.zr, p] = block(p, 3);      % wells, zero frames (t>0), zero-run starts
    [L.pj, p] = block(p, 4);      % up2 jumps from 1-3 & persist; down2 from 2-3 & persist
    [L.zl, p] = block(p, 3);      % zero runs of length 1, 2-3, >=4
    L.n = p;
end

function [idx, p] = block(p, n)
    idx = p + (1:n);
    p = p + n;
end

function b = binOf(x, L)
    b = zeros(size(x));
    for k = 1:L.nb
        b(x >= L.lo(k) & x <= L.hi(k)) = k;
    end
end

function V = wellMatrix(Y, wells, L)
% Per-well sufficient statistics for all wells at once (rows = wells).
% Y is a cell array of count vectors aligned with wells(i).t, or a
% NaN-padded matrix (rows = frames, columns = wells).
    nW = numel(wells); nb = L.nb;
    lens = arrayfun(@(w) numel(w.t), wells(:));
    if iscell(Y)
        y = vertcat(Y{:}); y = y(:);
    else
        y = Y(~isnan(Y)); y = y(:);
    end
    t = vertcat(wells.t); t = t(:);
    w = repelemCompat((1:nW)', lens);
    V = zeros(nW, L.n);
    if numel(y) < 2, return; end

    % --- zero frames and zero runs (frames after time 0)
    first = [true; w(2:end) ~= w(1:end-1)];
    isz = y == 0 & ~first;
    prevPos = [false; y(1:end-1) > 0] & ~first;
    V(:, L.zr) = [ones(nW,1), accumarray(w, isz, [nW 1]), ...
                  accumarray(w, isz & prevPos, [nW 1])];
    % zero-run lengths (runs that start after a positive count)
    st = find(isz & prevPos);
    if ~isempty(st)
        len = zeros(size(st));
        for kk = 1:numel(st)
            e = st(kk);
            while e < numel(y) && isz(e+1) && w(e+1) == w(st(kk)), e = e + 1; end
            len(kk) = e - st(kk) + 1;
        end
        cls3 = 1 + (len >= 2) + (len >= 4);
        V(:, L.zl) = acc(w(st), cls3, 1, nW, 3);
    end

    % --- one-step transitions within a well on the 4-h grid
    k0 = find(w(1:end-1) == w(2:end) & abs(diff(t) - 4) < 1e-9);
    y0 = y(k0); y1 = y(k0+1); wk = w(k0); d = y1 - y0;
    b0 = binOf(y0, L);
    sel = y0 >= 1 & b0 > 0;
    V(:, L.s3(1:nb)) = acc(wk(sel), b0(sel), 1, nW, nb);
    s2 = sel & y1 == 0;
    V(:, L.s3(nb+(1:nb))) = acc(wk(s2), b0(s2), 1, nW, nb);
    cls = 1 + (d >= -1) + (d >= 0) + (d >= 1) + (d >= 2);
    m = y0 >= 1 & y0 <= 3;
    V(:, L.s4) = acc(wk(m), (y0(m)-1)*5 + cls(m), 1, nW, 15);
    m = y0 >= 21 & y1 > 0;
    V(:, L.lg) = [accumarray(wk(m),1,[nW 1]), accumarray(wk(m),log(y1(m)./y0(m)),[nW 1])];
    m = y0 >= 21 & y0 <= 50;
    V(:, L.to) = [accumarray(wk(m),1,[nW 1]), accumarray(wk(m),d(m),[nW 1]), ...
                  accumarray(wk(m),d(m).^2,[nW 1]), accumarray(wk(m),y0(m),[nW 1])];

    % --- triples (two consecutive valid steps)
    okStep = false(numel(y),1); okStep(k0) = true;      % step k -> k+1 valid
    kt = find(okStep(1:end-1) & okStep(2:end));
    a = y(kt); mm = y(kt+1); c = y(kt+2); wt = w(kt);
    bA = binOf(a, L);
    keep = a >= 1 & bA > 0;
    a = a(keep); mm = mm(keep); c = c(keep); wt = wt(keep); bA = bA(keep);
    lowN = min(a,c); highN = max(a,c);
    flags = [ones(size(a)), mm < lowN - 1, mm > highN + 1, mm < lowN, ...
             mm > highN, mm == 0 & lowN >= 1];
    for q = 1:6
        V(:, L.s1((q-1)*nb + (1:nb))) = acc(wt, bA, flags(:,q), nW, nb);
    end
    dA = mm - a; dB = c - mm;
    vals = [ones(size(a)), dA, dB, dA.^2, dB.^2, dA.*dB, a];
    nz = mm > 0 & c > 0;
    for q = 1:7
        V(:, L.s2((q-1)*nb + (1:nb))) = acc(wt(nz), bA(nz), vals(nz,q), nW, nb);
        V(:, L.s2z((q-1)*nb + (1:nb))) = acc(wt, bA, vals(:,q), nW, nb);
    end
    V(:, L.fl) = [accumarray(wt, a==1 & mm==2, [nW 1]), ...
                  accumarray(wt, a==1 & mm==2 & c==1, [nW 1]), ...
                  accumarray(wt, a==2 & mm==1, [nW 1]), ...
                  accumarray(wt, a==2 & mm==1 & c==2, [nW 1])];
    up2 = a <= 3 & mm - a >= 2;
    dn2 = a >= 2 & a <= 3 & a - mm >= 2;
    V(:, L.pj) = [accumarray(wt, up2, [nW 1]), accumarray(wt, up2 & c >= mm - 1, [nW 1]), ...
                  accumarray(wt, dn2, [nW 1]), accumarray(wt, dn2 & c <= mm + 1, [nW 1])];
end

function M = acc(rows, cols, vals, nr, nc)
    if isempty(rows), M = zeros(nr, nc); return; end
    if isscalar(vals), vals = vals*ones(size(rows)); end
    M = accumarray([rows(:) cols(:)], double(vals(:)), [nr nc]);
end

function agg = aggregate(Y, wells, L)
    agg = sum(wellMatrix(Y, wells, L), 1);
end

% =========================================================================
% Statistics from aggregated sums (rows = replicates)
% =========================================================================
function S = computeStats(V, L)
    nb = L.nb;
    g = @(idx) V(:, idx);
    nT = g(L.s1(1:nb));
    S.n_triples = nT;
    S.dip2 = g(L.s1(nb+(1:nb))) ./ nT;
    S.spike2 = g(L.s1(2*nb+(1:nb))) ./ nT;
    S.dip1 = g(L.s1(3*nb+(1:nb))) ./ nT;
    S.spike1 = g(L.s1(4*nb+(1:nb))) ./ nT;
    S.dip0 = g(L.s1(5*nb+(1:nb))) ./ nT;
    [S.cov, S.corr, S.xbar, S.n_pairs] = pairStats(V, L.s2, nb);
    [S.cov_z, S.corr_z, S.xbar_z, S.n_pairs_z] = pairStats(V, L.s2z, nb);
    S.s2 = -S.cov;
    S.n_frames = g(L.s3(1:nb));
    S.pi0 = g(L.s3(nb+(1:nb))) ./ S.n_frames;
    S.pi0_x123 = sum(g(L.s3(nb+(1:3))),2) ./ sum(g(L.s3(1:3)),2);
    S.pi0_x4p = sum(g(L.s3(nb+(4:nb))),2) ./ sum(g(L.s3(4:nb)),2);
    S.inc_counts = g(L.s4);
    S.inc_share = zeros(size(V,1),15);
    for x = 1:3
        cols = (x-1)*5 + (1:5);
        S.inc_share(:,cols) = S.inc_counts(:,cols) ./ sum(S.inc_counts(:,cols),2);
    end
    lg = g(L.lg);
    S.r_high = lg(:,2) ./ lg(:,1) / 4;
    to = g(L.to);
    md = to(:,2)./to(:,1);
    vd = to(:,3)./to(:,1) - md.^2;
    S.turnover_21_50 = vd ./ (4 * to(:,4)./to(:,1));
    fl = g(L.fl);
    S.flicker_121 = fl(:,2)./fl(:,1);
    S.flicker_212 = fl(:,4)./fl(:,3);
    S.n12 = fl(:,1); S.n21 = fl(:,3);
    zr = g(L.zr);
    S.zero_frames_per_well = zr(:,2) ./ zr(:,1);
    S.runs_per_well = zr(:,3) ./ zr(:,1);
    S.mean_run_length = zr(:,2) ./ max(zr(:,3), eps);
    S.mean_run_length(zr(:,3) == 0) = 0;
    pj = g(L.pj);
    S.persist_up2 = pj(:,2) ./ pj(:,1);
    S.persist_down2 = pj(:,4) ./ pj(:,3);
    S.n_up2 = pj(:,1); S.n_down2 = pj(:,3);
    zl = g(L.zl);
    S.zrun_len1 = zl(:,1) ./ sum(zl,2);
    S.zrun_len2_3 = zl(:,2) ./ sum(zl,2);
    S.zrun_len4p = zl(:,3) ./ sum(zl,2);
    % birth-death compatibility from x = 1 (first-order rates per hour)
    pUp1 = sum(S.inc_share(:,4:5),2);
    pDn1 = sum(S.inc_share(:,1:2),2);
    S.pUp1 = pUp1; S.pDown1 = pDn1;
    S.lambda1 = -log(max(1 - pUp1, eps)) / 4;
    S.mu1 = -log(max(1 - pDn1, eps)) / 4;
    S.r_from_x1 = S.lambda1 - S.mu1;
    S.pDown1_pred = 1 - exp(-4 * max(S.lambda1 - S.r_high, 0));
end

function [cv, cr, xb, n] = pairStats(V, idx, nb)
    n = V(:, idx(1:nb));
    Sa = V(:, idx(nb+(1:nb)));  Sb = V(:, idx(2*nb+(1:nb)));
    Saa = V(:, idx(3*nb+(1:nb))); Sbb = V(:, idx(4*nb+(1:nb)));
    Sab = V(:, idx(5*nb+(1:nb))); Sx = V(:, idx(6*nb+(1:nb)));
    ma = Sa./n; mb = Sb./n;
    cv = Sab./n - ma.*mb;
    va = Saa./n - ma.^2; vb = Sbb./n - mb.^2;
    cr = cv ./ sqrt(va.*vb);
    xb = Sx./n;
end

% =========================================================================
% Bootstrap multiplicities (whole wells, stratified by N0)
% =========================================================================
function W = bootstrapMultiplicity(N0, B)
    nW = numel(N0);
    W = zeros(B, nW);
    strata = unique(N0);
    for s = 1:numel(strata)
        idx = find(N0 == strata(s));
        ns = numel(idx);
        draws = randi(ns, B, ns);
        for j = 1:ns
            W(:, idx(j)) = sum(draws == j, 2);
        end
    end
end

% =========================================================================
% Null simulations on the exact design
% =========================================================================
function Y = simulateDiffusionNull(wells, model, theta, dt, seed)
    tmax = max(arrayfun(@(w) w.t(end), wells));
    tgrid = (0:dt:tmax)';
    x0 = [wells.N0];
    try
        res = simulateSDE(model.drift_handle, model.diffusion_handle, [], [], ...
            x0, tgrid, theta, numel(wells), 'EM', seed, 'absorb_zero', struct());
        P = res.paths;
    catch
        % Octave fallback (Phase 2 simulators call string()): the same
        % Euler-Maruyama scheme with absorbing zero, written inline.
        P = inlineEulerAbsorb(model, theta, x0, tgrid, seed);
    end
    Y = cell(numel(wells),1);
    for i = 1:numel(wells)
        k = round(wells(i).t / dt) + 1;
        Y{i} = max(round(P(k, i)), 0);
    end
end

function P = inlineEulerAbsorb(model, theta, x0, tgrid, seed)
    rng(seed,'twister');
    M = numel(x0);
    P = zeros(numel(tgrid), M);
    x = x0(:)';
    P(1,:) = x;
    absorbed = x <= 0;
    for j = 2:numel(tgrid)
        dt = tgrid(j) - tgrid(j-1);
        dW = sqrt(dt) * randn(1, M);
        xn = x + model.drift_handle(x, theta)*dt + model.diffusion_handle(x, theta).*dW;
        absorbed = absorbed | xn <= 0;
        xn(absorbed) = 0;
        x = xn;
        P(j,:) = x;
    end
end

function out = simulateBDNull(wells, lambda, mu, seed)
% Exact linear birth-death counts on the well design: NaN-padded matrix
% (rows = frames, columns = wells).
    rng(seed,'twister');
    nW = numel(wells);
    nObs = arrayfun(@(w) numel(w.t), wells);
    X = [wells.N0]';
    out = zeros(max(nObs), nW);
    out(1,:) = X';
    for j = 2:max(nObs)
        active = find(nObs >= j);
        dtj = zeros(nW,1);
        for i = active', dtj(i) = wells(i).t(j) - wells(i).t(j-1); end
        % all wells share the 4-h grid; guard any irregular step by looping
        steps = unique(dtj(active));
        for s = steps'
            ii = active(dtj(active) == s);
            X(ii) = bdStep(X(ii), lambda, mu, s);
        end
        out(j, active) = X(active)';
    end
    for i = 1:nW, out(nObs(i)+1:end, i) = NaN; end
end

function Xn = bdStep(X, lambda, mu, t)
% Exact linear birth-death transition (Kendall): each cell independently
% leaves 0 descendants w.p. alpha, otherwise a geometric number >= 1.
    if abs(lambda - mu) < 1e-12
        alpha = lambda*t/(1+lambda*t); beta = alpha;
    else
        e = exp((lambda - mu)*t);
        alpha = mu*(e - 1)/(lambda*e - mu);
        beta = lambda*(e - 1)/(lambda*e - mu);
    end
    X = X(:);
    owner = repelemCompat((1:numel(X))', X);
    surv = rand(numel(owner),1) > alpha;
    owner = owner(surv);
    if beta > 0
        extra = floor(log(rand(numel(owner),1)) / log(beta));
    else
        extra = zeros(numel(owner),1);
    end
    Xn = accumarray(owner, 1 + extra, [numel(X) 1]);
end

function v = repelemCompat(vals, counts)
    counts = counts(:); vals = vals(:);
    v = zeros(sum(counts),1);
    e = cumsum(counts);
    s = e - counts + 1;
    for k = find(counts > 0)'
        v(s(k):e(k)) = vals(k);
    end
end

% =========================================================================
% Observation model (nested): multiplicative + binomial/Poisson miscount,
% two-state Markov dropout.  sigma_m = 0 gives O1; q = 0 gives O2.
% =========================================================================
function par = fullPar(par)
% Fill optional observation-model fields with values that switch them off.
    d = struct('sigma_m',0,'eps',1,'p_u',0,'p_o',0,'pi_e',0,'q',0, ...
               'mode','none','h',0,'rho',1,'g',0,'p_m',0);
    f = fieldnames(d);
    for k = 1:numel(f)
        if ~isfield(par, f{k}), par.(f{k}) = d.(f{k}); end
    end
end

function Y = observeMatrix(X, par)
% X: NaN-padded latent counts (frames x wells). Frame 1 (time 0, the seeded
% count N0) is observed without error, as in the data.
%   hidden cells (mode 'hidden', Revision 1): each visible cell starts a
%       hiding event w.p. h per frame; an event hides 1+Geom(g) cells; each
%       hidden cell reappears w.p. rho per frame. rho=1, g=0 is binomial.
%   post-mitotic merging (mode 'mitotic', variant 1b): each new daughter
%       pair, D_t = max(X_t - X_{t-1}, 0), is counted as one cell w.p. p_m;
%       a merged pair separates w.p. rho per frame.
%   multiplicative jitter (Revision 2): eta = 0 w.p. 1-eps, otherwise
%       N(0, sigma_m^2/eps), so the jitter variance is fixed as eps varies.
%   Then Y = round((X - M) e^eta) - Bin(X - M, p_u) + Poisson(p_o), and a
%   two-state Markov dropout (entry pi_e, persistence q) sets Y = 0.
    par = fullPar(par);
    [nT, nW] = size(X);
    M = zeros(nT, nW);
    if ~strcmp(par.mode, 'none')
        m = zeros(1, nW);
        for k = 2:nT
            xk = X(k,:); ok = ~isnan(xk); xk(~ok) = 0;
            m = m - binomialDraw(m(:), par.rho)';            % reappear
            m = min(m, xk);
            if strcmp(par.mode, 'hidden')
                vis = xk - m;
                ev = binomialDraw(vis(:), par.h)';           % hiding events
                add = ev;
                if par.g > 0 && any(ev > 0)
                    owner = repelemCompat((1:nW)', ev(:));
                    extra = floor(log(rand(numel(owner),1)) / log(par.g));
                    add = add + accumarray(owner, extra, [nW 1])';
                end
                m = m + min(add, vis);
            else
                xp = X(k-1,:); xp(isnan(xp)) = 0;
                D = max(xk - xp, 0);
                m = m + binomialDraw(D(:), par.p_m)';
                m = min(m, floor(xk/2));                     % a pair hides one cell
            end
            m(~ok) = 0;
            M(k,:) = m;
        end
    end
    Y = X;
    body = false(size(X)); body(2:end,:) = true;
    valid = ~isnan(X) & body;
    x = X(valid) - M(valid);
    if par.sigma_m > 0
        sb = par.sigma_m / sqrt(par.eps);
        eta = sb * randn(size(x));
        if par.eps < 1, eta(rand(size(x)) >= par.eps) = 0; end
        xm = round(x .* exp(eta));
    else
        xm = x;
    end
    Bu = binomialDraw(x, par.p_u);
    Bo = poissonDraw(numel(x), par.p_o);
    Y(valid) = max(xm - Bu + Bo, 0);
    if par.pi_e > 0
        D = false(1, nW);
        for k = 2:nT
            u = rand(1, nW);
            D = (D & u < par.q) | (~D & u < par.pi_e);
            rowValid = valid(k,:);
            Y(k, D & rowValid) = 0;
        end
    end
end

function B = binomialDraw(X, p)
    B = zeros(size(X));
    if p <= 0, return; end
    small = X <= 30;
    if any(small)
        Xs = X(small);
        owner = repelemCompat((1:numel(Xs))', Xs);
        hit = rand(numel(owner),1) < p;
        B(small) = accumarray(owner(hit), 1, [numel(Xs) 1]);
    end
    big = ~small;
    if any(big)
        m = X(big)*p; s = sqrt(X(big)*p*(1-p));
        B(big) = min(max(round(m + s.*randn(sum(big),1)), 0), X(big));
    end
end

function K = poissonDraw(n, m)
    K = zeros(n,1);
    if m <= 0, return; end
    U = rand(n,1);
    p = exp(-m); F = p; k = 0;
    active = U > F;
    while any(active) && k < 50
        k = k + 1;
        p = p*m/k; F = F + p;
        K(active) = k;
        active = U > F;
    end
end

% =========================================================================
% Step 3 zero runs
% =========================================================================
function Z = zeroRunTable(wells)
    Z = struct('id',{},'N0',{},'date',{},'well',{},'start_h',{},'len',{}, ...
        'x_pre',{},'x_post',{},'class',{},'dieoff',{},'final',{});
    for i = 1:numel(wells)
        y = wells(i).y; t = wells(i).t;
        isz = y == 0;
        if ~any(isz), continue; end
        dz = diff([0; isz; 0]);
        st = find(dz == 1); en = find(dz == -1) - 1;
        for k = 1:numel(st)
            pre = NaN; post = NaN;
            if st(k) > 1, pre = y(st(k)-1); end
            if en(k) < numel(y), post = y(en(k)+1); end
            if isnan(post)
                cls = 'terminal_zero';
            elseif ~isnan(pre) && abs(post - pre) <= 2
                cls = 'dropout';
            else
                cls = 'unexplained_recovery';
            end
            Z(end+1) = struct('id',wells(i).id,'N0',wells(i).N0, ...
                'date',wells(i).date,'well',wells(i).well,'start_h',t(st(k)), ...
                'len',en(k)-st(k)+1,'x_pre',pre,'x_post',post,'class',cls, ...
                'dieoff',wells(i).dieoff,'final',y(end)); %#ok<AGROW>
        end
    end
end

% =========================================================================
% Step 5 calibration
% =========================================================================
function mom = momentCalibration(Sd, Sb, L)
% Linear (O1): Var(Y|X) = X p_u (1-p_u) + p_o => s2(x) = slope*x + intercept.
% Quadratic (nested): s2(x) = c0 + a x + b x^2, b ~ exp(sigma_m^2) - 1.
    use = 1:7;                                    % bins up to 50 cells
    [sl, ic] = wls(Sd.xbar(use), Sd.s2(use), Sd.n_pairs(use));
    B = size(Sb.s2,1);
    slB = zeros(B,1); icB = zeros(B,1);
    qB = zeros(B,3);
    for b = 1:B
        [slB(b), icB(b)] = wls(Sb.xbar(b,use), Sb.s2(b,use), Sb.n_pairs(b,use));
        qB(b,:) = wls2(Sb.xbar(b,use), Sb.s2(b,use), Sb.n_pairs(b,use));
    end
    qd = wls2(Sd.xbar(use), Sd.s2(use), Sd.n_pairs(use));
    sgFun = @(b) sqrt(log(1 + max(b, 0)));
    mom.quad_c0 = [qd(1), pct(qB(:,1))];
    mom.quad_a = [qd(2), pct(qB(:,2))];
    mom.quad_b = [qd(3), pct(qB(:,3))];
    mom.sigma_m = [sgFun(qd(3)), pct(sgFun(qB(:,3)))];
    mom.slope = [sl, pct(slB)];
    mom.intercept = [ic, pct(icB)];
    puFun = @(s) (1 - sqrt(max(1 - 4*min(max(s,0),0.25), 0)))/2;
    mom.p_u = [puFun(sl), pct(arrayfun(puFun, slB))];
    mom.p_o = [max(ic,0), pct(max(icB,0))];
    mom.pi0_x123 = [Sd.pi0_x123, pct(Sb.pi0_x123)];
    mom.pi0_x4p = [Sd.pi0_x4p, pct(Sb.pi0_x4p)];
    mom.note = 'bins 1-50 cells; weights = number of increment pairs';
    mom.use_bins = L.labels(use);
end

function beta = wls2(x, y, w)
    x = x(:); y = y(:); w = w(:);
    ok = isfinite(x) & isfinite(y) & w >= 40;
    x = x(ok); y = y(ok); w = w(ok);
    if numel(x) < 3, beta = [NaN NaN NaN]; return; end
    X = [ones(size(x)) x x.^2];
    beta = ((X' * (w .* X)) \ (X' * (w .* y)))';
end

function [slope, icpt] = wls(x, y, w)
    x = x(:); y = y(:); w = w(:);
    ok = isfinite(x) & isfinite(y) & w >= 40;
    x = x(ok); y = y(ok); w = w(ok);
    if numel(x) < 2, slope = NaN; icpt = NaN; return; end
    X = [ones(size(x)) x];
    beta = (X' * (w .* X)) \ (X' * (w .* y));
    icpt = beta(1); slope = beta(2);
end

function q = pct(v)
    v = sort(v(isfinite(v)));
    if isempty(v), q = [NaN NaN]; return; end
    q = [quantileSimple(v,0.025), quantileSimple(v,0.975)];
end

function q = quantileSimple(v, p)
    v = sort(v(:));
    n = numel(v);
    h = (n - 1)*p + 1;
    lo = floor(h); hi = min(lo + 1, n);
    q = v(lo) + (h - lo)*(v(hi) - v(lo));
end

function m = smmTarget(S)
% Summary vector matched in the simulated method of moments.
    m = [S.dip1(:,1:3), S.spike1(:,1:3), S.corr(:,1:7), ...
         S.inc_share(:,[1:4 6:9 11:14]), S.pi0(:,1:3), S.pi0_x4p, ...
         S.runs_per_well, S.mean_run_length];
end

function T = smmSetup(Sd, Sb)
    T.mData = smmTarget(Sd);
    mBoot = smmTarget(Sb);
    v = zeros(1, numel(T.mData));
    for j = 1:numel(T.mData)
        col = mBoot(:,j); col = col(isfinite(col));
        if numel(col) > 2, v(j) = var(col); else, v(j) = NaN; end
    end
    w = 1 ./ max(v, 1e-8);
    w(~isfinite(w) | ~isfinite(T.mData)) = 0;
    T.w = w;
end

function [lambda, mu] = bdRates(s, r)
    lambda = max((s + r)/2, r);
    mu = max(lambda - r, 0);
end

function cache = latentCache(wells, tfs, turnover, r, R, seedBase)
% Common latent birth-death replicates for every turnover factor.
    cache = struct('tf',{},'s',{},'lambda',{},'mu',{},'X',{});
    for a = 1:numel(tfs)
        s = tfs(a)*turnover;
        [lambda, mu] = bdRates(s, r);
        X = cell(R,1);
        for k = 1:R
            X{k} = simulateBDNull(wells, lambda, mu, seedBase + 1000*a + k);
        end
        cache(a) = struct('tf',tfs(a),'s',s,'lambda',lambda,'mu',mu,'X',{X});
    end
end

function [D, Sp] = smmEval(par, Xlist, wells, L, T, seedObs)
% Distance of one observation-model parameter set; common random numbers.
    rng(seedObs, 'twister');
    R = numel(Xlist);
    agg = zeros(R, L.n);
    for k = 1:R
        agg(k,:) = aggregate(observeMatrix(Xlist{k}, par), wells, L);
    end
    Sp = computeStats(sum(agg,1), L);               % pooled over replicates
    dlt = smmTarget(Sp) - T.mData;
    dlt(~isfinite(dlt)) = 0;
    D = sum(T.w .* dlt.^2) / (1 + 1/R);
end

function par = mkPar(sigma_m, p_u, p_o, pi_e, q)
    par = struct('sigma_m',sigma_m,'p_u',p_u,'p_o',p_o,'pi_e',pi_e,'q',q);
end

function S = statsUnder(wells, lambda, mu, par, R, seedBase, L)
% Statistics (rows = replicates) on fresh latent replicates.
    agg = zeros(R, L.n);
    for k = 1:R
        X = simulateBDNull(wells, lambda, mu, seedBase + k);
        rng(seedBase + 500 + k, 'twister');
        agg(k,:) = aggregate(observeMatrix(X, par), wells, L);
    end
    S = computeStats(agg, L);
end

function [G, best, Sbest] = legacyCalibration(wells, T, r, turnover, o, L)
% Legacy O1 + O2: binomial/Poisson miscount and independent per-frame
% dropout (sigma_m = 0, q = 0). Kept as a sensitivity calibration.
    cache = latentCache(wells, o.grid_turnover_factor, turnover, r, ...
        o.smm_reps, o.seed + 50000);
    G = [];
    for a = 1:numel(cache)
        for pu = o.grid_pu
            for po = o.grid_po
                for p0 = o.grid_pi0
                    par = mkPar(0, pu, po, p0, 0);
                    D = smmEval(par, cache(a).X, wells, L, T, o.seed + 90000);
                    G(end+1,:) = [cache(a).tf, cache(a).s, cache(a).lambda, ...
                        cache(a).mu, 0, pu, po, p0, 0, D]; %#ok<AGROW>
                end
            end
        end
    end
    [~, ord] = sort(G(:,end)); G = G(ord,:);
    best = rowToBest(G(1,:), 0);
    Sbest = statsUnder(wells, best.lambda, best.mu, parOf(best), ...
        o.nest_reps_refine, o.seed + 70000, L);
end

function [G, best, Sbest] = nestedCalibration(wells, T, r, turnover, o, L, clk)
% Stage 1: latent turnover x miscount (sigma_m, p_u, p_o), no dropout.
% Stage 2: best stage-1 cells x dropout (pi_e, q).
% Stage 3: refine the best cells with more latent replicates.
    cache = latentCache(wells, o.nest_turnover_factor, turnover, r, ...
        o.nest_reps_coarse, o.seed + 60000);
    G = [];
    for a = 1:numel(cache)
        for sg = o.nest_sigma
            for pu = o.nest_pu
                for po = o.nest_po
                    par = mkPar(sg, pu, po, 0, 0);
                    D = smmEval(par, cache(a).X, wells, L, T, o.seed + 91000);
                    G(end+1,:) = [1, cache(a).tf, cache(a).s, cache(a).lambda, ...
                        cache(a).mu, sg, pu, po, 0, 0, D]; %#ok<AGROW>
                end
            end
        end
    end
    fprintf('T0: nested stage 1 (%d cells) done (%.1f s).\n', size(G,1), toc(clk));
    [~, ord] = sort(G(:,end)); top = G(ord(1:min(o.nest_top_stage1, end)),:);
    for k = 1:size(top,1)
        a = find([cache.tf] == top(k,2), 1);
        for pe = o.nest_pie
            for q = o.nest_q
                if pe == 0 && q > 0, continue; end
                par = mkPar(top(k,6), top(k,7), top(k,8), pe, q);
                D = smmEval(par, cache(a).X, wells, L, T, o.seed + 91000);
                G(end+1,:) = [2, top(k,2:5), top(k,6:8), pe, q, D]; %#ok<AGROW>
            end
        end
    end
    fprintf('T0: nested stage 2 done (%.1f s).\n', toc(clk));
    stage2 = G(G(:,1) == 2, :);
    [~, ord] = sort(stage2(:,end));
    ref = stage2(ord(1:min(o.nest_refine_top, end)),:);
    cacheR = latentCache(wells, unique(ref(:,2))', turnover, r, ...
        o.nest_reps_refine, o.seed + 80000);
    for k = 1:size(ref,1)
        a = find([cacheR.tf] == ref(k,2), 1);
        par = mkPar(ref(k,6), ref(k,7), ref(k,8), ref(k,9), ref(k,10));
        D = smmEval(par, cacheR(a).X, wells, L, T, o.seed + 92000);
        G(end+1,:) = [3, ref(k,2:10), D]; %#ok<AGROW>
    end
    fprintf('T0: nested stage 3 done (%.1f s).\n', toc(clk));
    st3 = G(G(:,1) == 3, :);
    [~, ord] = sort(st3(:,end));
    best = rowToBest(st3(ord(1),2:end), 1);
    [~, ordAll] = sortrows([G(:,1), G(:,end)], [-1 2]);
    G = G(ordAll,:);
    Sbest = statsUnder(wells, best.lambda, best.mu, parOf(best), ...
        o.nest_reps_refine, o.seed + 71000, L);
end

function b = rowToBest(row, ~)
% row = [tf s lambda mu sigma_m p_u p_o pi_e q distance]
    b = struct('turnover_factor',row(1),'turnover',row(2),'lambda',row(3), ...
        'mu',row(4),'sigma_m',row(5),'p_u',row(6),'p_o',row(7),'pi_e',row(8), ...
        'q',row(9),'distance',row(10));
end

function par = parOf(b)
    par = mkPar(b.sigma_m, b.p_u, b.p_o, b.pi_e, b.q);
end

function v = missVar(par, xs, nsim)
% Stationary variance of the miscount error Y - X at fixed true counts xs
% (no dropout, no new divisions): a constant latent path of 41 frames,
% variance over frames 21-41 after the hidden-cell process has mixed.
    v = zeros(size(xs));
    p = fullPar(par); p.pi_e = 0;
    for k = 1:numel(xs)
        X = repmat(xs(k), 41, nsim);
        Y = observeMatrix(X, p);
        e = Y(21:41,:) - xs(k);
        v(k) = var(e(:));
    end
end

function [brk, S1, S1b, S0] = bracketScenarios(wells, best, Sd, o, L)
    if ~isfield(best, 'par'), best.par = parOf(best); end
    best.p_o = best.par.p_o; best.pi_e = best.par.pi_e; best.q = best.par.q;
% O1-only and O1b-only, each matched (weighted least squares over the
% 1-50-cell bins) to the miscount variance curve of the nested fit.
% Dropout (pi_e, q) is kept at its calibrated values in both.
    rng(o.seed + 93000, 'twister');
    xs = round(Sd.xbar(1:7)); wts = Sd.n_pairs(1:7);
    vTarget = missVar(best.par, xs, 2000);
    puGrid = 0:0.005:0.5; e1 = inf(size(puGrid));
    for k = 1:numel(puGrid)
        rng(o.seed + 93100, 'twister');
        v = missVar(mkPar(0, puGrid(k), best.p_o, 0, 0), xs, 400);
        e1(k) = sum(wts .* (v - vTarget).^2);
    end
    [~, k1] = min(e1);
    sgGrid = 0:0.0025:0.30; e2 = inf(size(sgGrid));
    for k = 1:numel(sgGrid)
        rng(o.seed + 93200, 'twister');
        v = missVar(mkPar(sgGrid(k), 0, 0, 0, 0), xs, 400);
        e2(k) = sum(wts .* (v - vTarget).^2);
    end
    [~, k2] = min(e2);
    brk.xs = xs; brk.var_target = vTarget;
    brk.O1 = mkPar(0, puGrid(k1), best.p_o, best.pi_e, best.q);
    brk.O1b = mkPar(sgGrid(k2), 0, 0, best.pi_e, best.q);
    brk.O0 = mkPar(0, 0, 0, 0, 0);
    S1 = statsUnder(wells, best.lambda, best.mu, brk.O1, o.nest_reps_refine, o.seed + 72000, L);
    S1b = statsUnder(wells, best.lambda, best.mu, brk.O1b, o.nest_reps_refine, o.seed + 73000, L);
    S0 = statsUnder(wells, best.lambda, best.mu, brk.O0, o.nest_reps_refine, o.seed + 74000, L);
end

function fc = fitCheck(Ssim, Sd, Sb)
% Prespecified fit check (Appendix A). The model expectation is the
% statistic pooled over the simulated replicates.
    pooled = @(M) median(M, 1);
    ci = @(M, j) pct(M(:,j));
    % C1 lag-1 correlation, bins 1-50 cells: >= 5 of 7 within data 95% CI
    c = pooled(Ssim.corr); n1 = 0;
    for j = 1:7
        q = ci(Sb.corr, j);
        n1 = n1 + (c(j) >= q(1) && c(j) <= q(2));
    end
    % C2 increment classes at x = 1, 2, 3: >= 12 of 15 shares within CI
    sh = pooled(Ssim.inc_share); n2 = 0;
    for j = 1:15
        q = ci(Sb.inc_share, j);
        n2 = n2 + (sh(j) >= q(1) - 1e-12 && sh(j) <= q(2) + 1e-12);
    end
    % C3 zero runs: runs per well and mean run length both within CI
    rpw = pooled(Ssim.runs_per_well); mrl = pooled(Ssim.mean_run_length);
    q1 = pct(Sb.runs_per_well); q2 = pct(Sb.mean_run_length);
    c3a = rpw >= q1(1) && rpw <= q1(2);
    c3b = mrl >= q2(1) && mrl <= q2(2);
    fc = struct('corr_bins_within_ci',n1,'C1_pass',n1 >= 5, ...
        'increment_shares_within_ci',n2,'C2_pass',n2 >= 12, ...
        'runs_per_well',rpw,'runs_per_well_ci',q1,'mean_run_length',mrl, ...
        'mean_run_length_ci',q2,'C3_pass',c3a && c3b, ...
        'pass',(n1 >= 5) && (n2 >= 12) && c3a && c3b);
end

% =========================================================================
% Step 5f: revision (Appendix A.5)
% =========================================================================
function par = revPar(mode, a, b, c, sigma, epsv, po, pie)
% mode 'hidden': a = h, b = rho, c = g; mode 'mitotic': a = p_m, b = rho.
    par = fullPar(struct('mode',mode,'sigma_m',sigma,'eps',epsv, ...
        'p_o',po,'pi_e',pie,'q',0,'rho',b));
    if strcmp(mode,'hidden'), par.h = a; par.g = c; else, par.p_m = a; end
end

function row = revRow(stage, ce, mode, a, b, c, sigma, epsv, po, pie, D)
    row = [stage, ce.tf, ce.s, ce.lambda, ce.mu, strcmp(mode,'mitotic') + 1, ...
           a, b, c, sigma, epsv, po, pie, D];
end

function [G, best, Sbest] = revisedCalibration(wells, T, r, turnover, o, L, clk, mode)
% Four-stage SMM for one structural variant ('hidden' or 'mitotic').
% G columns: stage tf s lambda mu variant a b c sigma eps p_o pi_e distance
    cache = latentCache(wells, o.rev_tf, turnover, r, o.rev_reps_coarse, o.seed + 61000);
    seedObs = o.seed + 94000;
    G = [];
    if strcmp(mode,'hidden')
        aGrid = o.rev_h; cGrid = o.rev_g; topA = o.rev_topA_hidden; topB = o.rev_topB_hidden;
    else
        aGrid = o.rev_pm; cGrid = 0; topA = o.rev_topA_mitotic; topB = o.rev_topB_mitotic;
    end
    % Stage A: structure x latent turnover
    for t = 1:numel(cache)
        for a = aGrid
            for b = o.rev_rho
                for c = cGrid
                    par = revPar(mode, a, b, c, 0.07, 1, 0.05, 0.001);
                    D = smmEval(par, cache(t).X, wells, L, T, seedObs);
                    G(end+1,:) = revRow(1, cache(t), mode, a, b, c, 0.07, 1, 0.05, 0.001, D); %#ok<AGROW>
                end
            end
        end
    end
    fprintf('T0: revision [%s] stage A (%d cells) done (%.1f s).\n', mode, size(G,1), toc(clk));
    % Stage B: jitter, overcount, dropout around the best structures
    A = G(G(:,1)==1,:); [~,ord] = sort(A(:,end)); A = A(ord(1:min(topA,end)),:);
    for k = 1:size(A,1)
        t = find([cache.tf] == A(k,2), 1);
        for sg = o.rev_sigma
            for ep = o.rev_eps
                for po = o.rev_po
                    for pe = o.rev_pie
                        par = revPar(mode, A(k,7), A(k,8), A(k,9), sg, ep, po, pe);
                        D = smmEval(par, cache(t).X, wells, L, T, seedObs);
                        G(end+1,:) = revRow(2, cache(t), mode, A(k,7), A(k,8), A(k,9), sg, ep, po, pe, D); %#ok<AGROW>
                    end
                end
            end
        end
    end
    fprintf('T0: revision [%s] stage B done (%.1f s).\n', mode, toc(clk));
    % Stage C: refine with fresh, larger latent replicates
    B = G(G(:,1)==2,:); [~,ord] = sort(B(:,end)); B = B(ord(1:min(topB,end)),:);
    cacheR = latentCache(wells, unique(B(:,2))', turnover, r, o.rev_reps_refine, o.seed + 81000);
    for k = 1:size(B,1)
        t = find([cacheR.tf] == B(k,2), 1);
        par = revPar(mode, B(k,7), B(k,8), B(k,9), B(k,10), B(k,11), B(k,12), B(k,13));
        D = smmEval(par, cacheR(t).X, wells, L, T, seedObs + 1);
        G(end+1,:) = [3, B(k,2:13), D]; %#ok<AGROW>
    end
    % Stage D: local grid around the stage-C best
    C = G(G(:,1)==3,:); [~,i0] = min(C(:,end)); c0 = C(i0,:);
    t = find([cacheR.tf] == c0(2), 1);
    for fa = [0.7 1 1.4]
        for fb = [0.8 1 1.25]
            if fa == 1 && fb == 1, continue; end
            a = c0(7)*fa; b = min(c0(8)*fb, 1);
            if strcmp(mode,'mitotic'), a = min(a, 1); end
            par = revPar(mode, a, b, c0(9), c0(10), c0(11), c0(12), c0(13));
            D = smmEval(par, cacheR(t).X, wells, L, T, seedObs + 1);
            G(end+1,:) = [4, c0(2:6), a, b, c0(9:13), D]; %#ok<AGROW>
        end
    end
    fprintf('T0: revision [%s] stages C-D done (%.1f s).\n', mode, toc(clk));
    CD = G(G(:,1) >= 3,:); [~,i1] = min(CD(:,end)); bb = CD(i1,:);
    best = struct('mode',mode,'stage',bb(1),'turnover_factor',bb(2),'turnover',bb(3), ...
        'lambda',bb(4),'mu',bb(5),'a',bb(7),'b',bb(8),'c',bb(9),'sigma',bb(10), ...
        'eps',bb(11),'p_o',bb(12),'pi_e',bb(13),'distance',bb(14));
    best.par = revPar(mode, bb(7), bb(8), bb(9), bb(10), bb(11), bb(12), bb(13));
    [~, ordAll] = sortrows([G(:,1), G(:,end)], [-1 2]);
    G = G(ordAll,:);
    Sbest = statsUnder(wells, best.lambda, best.mu, best.par, o.rev_reps_refine, ...
        o.seed + 75000 + 100*strcmp(mode,'mitotic'), L);
end

% =========================================================================
% Writers (plain fprintf for MATLAB/Octave compatibility)
% =========================================================================
function writeLong(fid, source, bin, quantity, est, lo, hi, n)
    fprintf(fid,'%s,%s,%s,%.8g,%.8g,%.8g,%.8g\n', source, bin, quantity, ...
        est, lo, hi, n);
end

function [e, lo, hi] = summarise(M, j, isData, Mboot)
% Data: estimate with bootstrap percentile CI. Null: median with 2.5/97.5% band.
    if isData
        e = M(1,j); q = pct(Mboot(:,j));
    else
        col = M(:,j); e = quantileSimple(col(isfinite(col)),0.5); q = pct(col);
    end
    lo = q(1); hi = q(2);
end

function emitBins(fid, S, L, fields, names, SRC)
    for s = 1:size(SRC,1)
        Ssrc = S.(SRC{s,2});
        isData = strcmp(SRC{s,2},'data');
        for f = 1:numel(fields)
            for k = 1:L.nb
                M = Ssrc.(fields{f}{1});
                nM = Ssrc.(fields{f}{2});
                [e, lo, hi] = summarise(M, k, isData, S.boot.(fields{f}{1}));
                if isData, n = nM(1,k); else, n = median(nM(:,k)); end
                writeLong(fid, SRC{s,1}, L.labels{k}, names{f}, e, lo, hi, n);
            end
        end
    end
end

function writeDipsSpikes(path, S, L, SRC)
    fid = fopen(path,'w');
    fprintf(fid,'source,origin_bin,quantity,estimate,ci_low,ci_high,n\n');
    fields = {{'dip2','n_triples'},{'spike2','n_triples'},{'dip1','n_triples'}, ...
              {'spike1','n_triples'},{'dip0','n_triples'}};
    names = {'dip_rate_ge2','spike_rate_ge2','dip_rate_ge1','spike_rate_ge1', ...
             'dip_to_zero_rate'};
    emitBins(fid, S, L, fields, names, SRC);
    fclose(fid);
end

function writeLag1(path, S, L, SRC)
    fid = fopen(path,'w');
    fprintf(fid,'source,origin_bin,quantity,estimate,ci_low,ci_high,n\n');
    fields = {{'corr','n_pairs'},{'cov','n_pairs'},{'s2','n_pairs'}, ...
              {'xbar','n_pairs'},{'corr_z','n_pairs_z'},{'cov_z','n_pairs_z'}};
    names = {'lag1_corr','lag1_cov','error_var_s2','mean_origin_count', ...
             'lag1_corr_incl_zeros','lag1_cov_incl_zeros'};
    emitBins(fid, S, L, fields, names, SRC);
    fclose(fid);
end

function writePi0(path, S, L, SRC)
    fid = fopen(path,'w');
    fprintf(fid,'source,origin_bin,quantity,estimate,ci_low,ci_high,n\n');
    emitBins(fid, S, L, {{'pi0','n_frames'}}, {'pi0_next_frame_zero'}, SRC);
    q = {'pi0_x123','1-3','pi0_pooled'; 'pi0_x4p','>=4','pi0_pooled'; ...
         'runs_per_well','all','zero_runs_per_well'; ...
         'mean_run_length','all','mean_zero_run_length_frames'; ...
         'zero_frames_per_well','all','zero_frames_per_well'};
    for s = 1:size(SRC,1)
        isData = strcmp(SRC{s,2},'data');
        for k = 1:size(q,1)
            M = S.(SRC{s,2}).(q{k,1});
            [e, lo, hi] = summarise(M, 1, isData, S.boot.(q{k,1}));
            writeLong(fid, SRC{s,1}, q{k,2}, q{k,3}, e, lo, hi, NaN);
        end
    end
    fclose(fid);
end

function writeIncrements(path, S, SRC)
    fid = fopen(path,'w');
    fprintf(fid,'source,origin_count,increment_class,share,ci_low,ci_high,n_origin\n');
    cls = {'<=-2','-1','0','+1','>=+2'};
    for s = 1:size(SRC,1)
        Ssrc = S.(SRC{s,2});
        isData = strcmp(SRC{s,2},'data');
        for x = 1:3
            cols = (x-1)*5 + (1:5);
            nOrig = sum(Ssrc.inc_counts(:,cols),2);
            for c = 1:5
                [e, lo, hi] = summarise(Ssrc.inc_share, cols(c), isData, S.boot.inc_share);
                if isData, n = nOrig(1); else, n = median(nOrig); end
                fprintf(fid,'%s,%d,%s,%.8g,%.8g,%.8g,%.8g\n', SRC{s,1}, x, ...
                    cls{c}, e, lo, hi, n);
            end
        end
    end
    fclose(fid);
end

function writeBDCheck(path, S, lambda, mu, r, SRC)
    fid = fopen(path,'w');
    fprintf(fid,'source,quantity,estimate,ci_low,ci_high,note\n');
    q = {'pUp1','P(up) from one cell in 4 h'; ...
         'pDown1','P(down) from one cell in 4 h'; ...
         'lambda1','birth rate implied by P(up|x=1), per h'; ...
         'mu1','death rate implied by P(down|x=1), per h'; ...
         'r_from_x1','lambda1 - mu1, per h'; ...
         'r_high','mean log growth from x>=21, per h'; ...
         'pDown1_pred','P(down|x=1) required if lambda1 and r_high were both true'; ...
         'turnover_21_50','Var(dY)/(4*mean x) at 21-50 cells, per h'; ...
         'flicker_121','share of 1->2 moves followed by 2->1'; ...
         'flicker_212','share of 2->1 moves followed by 1->2'; ...
         'n12','number of 1->2 moves (in triples)'; ...
         'n21','number of 2->1 moves (in triples)'};
    for s = 1:size(SRC,1)
        isData = strcmp(SRC{s,2},'data');
        for k = 1:size(q,1)
            M = S.(SRC{s,2}).(q{k,1});
            [e, lo, hi] = summarise(M, 1, isData, S.boot.(q{k,1}));
            fprintf(fid,'%s,%s,%.8g,%.8g,%.8g,"%s"\n', SRC{s,1}, q{k,1}, e, lo, hi, q{k,2});
        end
    end
    fprintf(fid,'null_bd,lambda_used,%.8g,NaN,NaN,"birth rate of the exact BD null"\n', lambda);
    fprintf(fid,'null_bd,mu_used,%.8g,NaN,NaN,"death rate of the exact BD null"\n', mu);
    fprintf(fid,'null_bd,r_used,%.8g,NaN,NaN,"net rate (M01 Layer-3 r)"\n', r);
    fclose(fid);
end

function writeCalibration(path, mom, scen, brk, primary, alt)
    fid = fopen(path,'w');
    fprintf(fid,'method,parameter,estimate,ci_low,ci_high,note\n');
    rows = {'slope_s2_vs_x',mom.slope,'linear fit: p_u(1-p_u)'; ...
            'intercept_s2',mom.intercept,'linear fit: p_o'; ...
            'p_u',mom.p_u,'linear fit: undercount probability per cell'; ...
            'p_o',mom.p_o,'linear fit: Poisson overcount mean per frame'; ...
            'quad_c0',mom.quad_c0,'quadratic fit s2 = c0 + a x + b x^2: c0'; ...
            'quad_a',mom.quad_a,'quadratic fit: a (binomial-type term)'; ...
            'quad_b',mom.quad_b,'quadratic fit: b (multiplicative term)'; ...
            'sigma_m',mom.sigma_m,'quadratic fit: sqrt(log(1+b))'; ...
            'pi0_x1to3',mom.pi0_x123,'one-step zero probability from 1-3 cells'; ...
            'pi0_x4plus',mom.pi0_x4p,'one-step zero probability from >=4 cells'};
    for k = 1:size(rows,1)
        v = rows{k,2};
        fprintf(fid,'method_of_moments,%s,%.8g,%.8g,%.8g,"%s"\n', rows{k,1}, v(1), v(2), v(3), rows{k,3});
    end
    f = {'mode','h','rho','g','p_m','sigma_m','eps','p_u','p_o','pi_e','q'};
    for k = 1:size(scen,1)
        par = fullPar(scen{k,7});
        fprintf(fid,'%s,lambda,%.8g,NaN,NaN,"latent birth rate"\n', scen{k,1}, scen{k,5});
        fprintf(fid,'%s,mu,%.8g,NaN,NaN,"latent death rate"\n', scen{k,1}, scen{k,6});
        for j = 1:numel(f)
            val = par.(f{j});
            if ischar(val)
                fprintf(fid,'%s,%s,NaN,NaN,NaN,"%s"\n', scen{k,1}, f{j}, val);
            else
                fprintf(fid,'%s,%s,%.8g,NaN,NaN,"observation-model parameter"\n', scen{k,1}, f{j}, val);
            end
        end
    end
    for b = {primary, alt}
        bb = b{1};
        fprintf(fid,'smm_v2_%s,distance,%.8g,NaN,NaN,"stage %d best; turnover factor %.3g"\n', ...
            bb.mode, bb.distance, bb.stage, bb.turnover_factor);
    end
    for k = 1:numel(brk.xs)
        fprintf(fid,'primary_miscount_variance,x=%d,%.8g,NaN,NaN,"stationary Var(Y-X | X=x), no dropout"\n', ...
            brk.xs(k), brk.var_target(k));
    end
    fclose(fid);
end

function writeGrid(path, G, header)
    fid = fopen(path,'w');
    fprintf(fid,'rank,%s\n', strjoin(header, ','));
    for k = 1:size(G,1)
        fprintf(fid,'%d', k);
        fprintf(fid,',%.6g', G(k,:));
        fprintf(fid,'\n');
    end
    fclose(fid);
end

function writeFitCheck(path, scen, fc)
    fid = fopen(path,'w');
    fprintf(fid,['scenario,corr_bins_within_ci_of_7,C1_pass,increment_shares_within_ci_of_15,' ...
        'C2_pass,runs_per_well,runs_per_well_ci_low,runs_per_well_ci_high,mean_run_length,' ...
        'mean_run_length_ci_low,mean_run_length_ci_high,C3_pass,overall_pass\n']);
    for k = 1:size(scen,1)
        f = fc{k};
        fprintf(fid,'%s,%d,%d,%d,%d,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%d,%d\n', scen{k,1}, ...
            f.corr_bins_within_ci, f.C1_pass, f.increment_shares_within_ci, f.C2_pass, ...
            f.runs_per_well, f.runs_per_well_ci(1), f.runs_per_well_ci(2), ...
            f.mean_run_length, f.mean_run_length_ci(1), f.mean_run_length_ci(2), ...
            f.C3_pass, f.pass);
    end
    fclose(fid);
end

function writeScenarios(path, scen, fc)
    fid = fopen(path,'w');
    fprintf(fid,['scenario,role,eligible_for_decision_by_design,passes_fit_check,' ...
        'enters_T1_decision,lambda,mu,mode,h,rho,g,p_m,sigma_m,eps,p_u,p_o,pi_e,q\n']);
    for k = 1:size(scen,1)
        par = fullPar(scen{k,7});
        enters = strcmp(scen{k,4},'yes') && fc{k}.pass;
        line = sprintf(',%.8g,%.8g,%s,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g', ...
            scen{k,5}, scen{k,6}, par.mode, par.h, par.rho, par.g, par.p_m, ...
            par.sigma_m, par.eps, par.p_u, par.p_o, par.pi_e, par.q);
        fprintf(fid,'%s,"%s",%s,%d,%d%s\n', scen{k,1}, scen{k,3}, scen{k,4}, ...
            fc{k}.pass, enters, line);
        if strcmp(scen{k,4},'yes')
            fprintf(fid,'%s_plus_O4,"primary + well-level rate heterogeneity (s_r set in T1)",yes,%d,%d%s\n', ...
                scen{k,1}, fc{k}.pass, enters, line);
        end
    end
    fclose(fid);
end

function writeValidation(path, S, scen, Sb)
% Out-of-target statistics: not in the SMM target, not a pass criterion.
    q = {'persist_up2','share of >=+2 jumps from 1-3 cells that persist next frame'; ...
         'persist_down2','share of <=-2 drops from 2-3 cells that persist next frame'; ...
         'flicker_121','share of 1->2 moves followed by 2->1'; ...
         'flicker_212','share of 2->1 moves followed by 1->2'; ...
         'zrun_len1','share of zero runs of length 1 frame'; ...
         'zrun_len2_3','share of zero runs of length 2-3 frames'; ...
         'zrun_len4p','share of zero runs of length >=4 frames'};
    fid = fopen(path,'w');
    fprintf(fid,'source,quantity,estimate,ci_low,ci_high,within_data_ci,note\n');
    for k = 1:size(q,1)
        e = S.data.(q{k,1})(1); c = pct(Sb.(q{k,1}));
        fprintf(fid,'data,%s,%.6g,%.6g,%.6g,NaN,"%s"\n', q{k,1}, e, c(1), c(2), q{k,2});
        for j = 1:size(scen,1)
            M = scen{j,2}.(q{k,1}); M = M(isfinite(M));
            if isempty(M), m = NaN; band = [NaN NaN]; else, m = median(M); band = pct(M); end
            fprintf(fid,'%s,%s,%.6g,%.6g,%.6g,%d,"%s"\n', scen{j,1}, q{k,1}, m, band(1), band(2), ...
                m >= c(1) && m <= c(2), q{k,2});
        end
    end
    for b = [7 8]
        for f = {'dip1','spike1'}
            e = S.data.(f{1})(1,b); c = pct(Sb.(f{1})(:,b));
            lab = sprintf('%s_bin%d', f{1}, b);
            fprintf(fid,'data,%s,%.6g,%.6g,%.6g,NaN,"rate in bin %d (7: 21-50, 8: >50 cells)"\n', lab, e, c(1), c(2), b);
            for j = 1:size(scen,1)
                M = scen{j,2}.(f{1})(:,b); m = median(M); band = pct(M);
                fprintf(fid,'%s,%s,%.6g,%.6g,%.6g,%d,"rate in bin %d"\n', scen{j,1}, lab, m, band(1), band(2), ...
                    m >= c(1) && m <= c(2), b);
            end
        end
    end
    fclose(fid);
end

function writeZeroRuns(path, Z)
    fid = fopen(path,'w');
    fprintf(fid,'trajectory_id,N0,experiment_date,well,start_time_h,run_length_frames,count_before,count_after,classification,source_dieoff_flag,final_count\n');
    for k = 1:numel(Z)
        z = Z(k);
        fprintf(fid,'%d,%d,%s,%s,%g,%d,%g,%g,%s,%d,%d\n', z.id, z.N0, z.date, ...
            z.well, z.start_h, z.len, z.x_pre, z.x_post, z.class, z.dieoff, z.final);
    end
    fclose(fid);
end

function writeSettings(path, o, theta, lambda, mu, turnover, nW)
    fid = fopen(path,'w');
    fprintf(fid,'setting,value\n');
    fprintf(fid,'n_wells,%d\n', nW);
    fprintf(fid,'n_boot,%d\n', o.n_boot);
    fprintf(fid,'n_null,%d\n', o.n_null);
    fprintf(fid,'dt_sim_h,%g\n', o.dt_sim);
    fprintf(fid,'seed,%d\n', o.seed);
    fprintf(fid,'theta_M01_r,%.10g\n', theta(1));
    fprintf(fid,'theta_M01_tau,%.10g\n', theta(2));
    fprintf(fid,'theta_M01_gamma,%.10g\n', theta(3));
    fprintf(fid,'bd_turnover_from_data,%.10g\n', turnover);
    fprintf(fid,'bd_lambda,%.10g\n', lambda);
    fprintf(fid,'bd_mu,%.10g\n', mu);
    fprintf(fid,'smm_reps,%d\n', o.smm_reps);
    fprintf(fid,'grid_pu,"%s"\n', num2str(o.grid_pu));
    fprintf(fid,'grid_po,"%s"\n', num2str(o.grid_po));
    fprintf(fid,'grid_pi0,"%s"\n', num2str(o.grid_pi0));
    fprintf(fid,'grid_turnover_factor,"%s"\n', num2str(o.grid_turnover_factor));
    fprintf(fid,'nest_turnover_factor,"%s"\n', num2str(o.nest_turnover_factor));
    fprintf(fid,'nest_sigma,"%s"\n', num2str(o.nest_sigma));
    fprintf(fid,'nest_pu,"%s"\n', num2str(o.nest_pu));
    fprintf(fid,'nest_po,"%s"\n', num2str(o.nest_po));
    fprintf(fid,'nest_pie,"%s"\n', num2str(o.nest_pie));
    fprintf(fid,'nest_q,"%s"\n', num2str(o.nest_q));
    fprintf(fid,'nest_reps_coarse,%d\n', o.nest_reps_coarse);
    fprintf(fid,'nest_top_stage1,%d\n', o.nest_top_stage1);
    fprintf(fid,'nest_refine_top,%d\n', o.nest_refine_top);
    fprintf(fid,'nest_reps_refine,%d\n', o.nest_reps_refine);
    fprintf(fid,'run_legacy,%d\n', o.run_legacy);
    fprintf(fid,'run_nested_v1,%d\n', o.run_nested_v1);
    fprintf(fid,'rev_tf,"%s"\n', num2str(o.rev_tf));
    fprintf(fid,'rev_h,"%s"\n', num2str(o.rev_h));
    fprintf(fid,'rev_rho,"%s"\n', num2str(o.rev_rho));
    fprintf(fid,'rev_g,"%s"\n', num2str(o.rev_g));
    fprintf(fid,'rev_pm,"%s"\n', num2str(o.rev_pm));
    fprintf(fid,'rev_sigma,"%s"\n', num2str(o.rev_sigma));
    fprintf(fid,'rev_eps,"%s"\n', num2str(o.rev_eps));
    fprintf(fid,'rev_po,"%s"\n', num2str(o.rev_po));
    fprintf(fid,'rev_pie,"%s"\n', num2str(o.rev_pie));
    fprintf(fid,'rev_reps_coarse,%d\n', o.rev_reps_coarse);
    fprintf(fid,'rev_reps_refine,%d\n', o.rev_reps_refine);
    fprintf(fid,'primary_rule,"lower SMM distance of Revision 1 (hidden) and variant 1b (mitotic) after stage D"\n');
    fprintf(fid,'fit_check,"C1: lag-1 corr within data 95%% CI in >=5 of 7 bins (1-50 cells); C2: >=12 of 15 increment shares (x=1,2,3) within CI; C3: zero runs per well and mean run length within CI"\n');
    fprintf(fid,'dip_rule_ge2,"Y_t < min(Y_t-1,Y_t+1) - 1"\n');
    fprintf(fid,'dropout_rule,"|count_after - count_before| <= 2"\n');
    if exist('OCTAVE_VERSION','builtin'), env = ['Octave ' OCTAVE_VERSION];
    else, env = ['MATLAB ' version]; end
    fprintf(fid,'environment,"%s"\n', env);
    fprintf(fid,'created,"%s"\n', datestr(now,'yyyy-mm-dd HH:MM:SS'));
    fclose(fid);
end

% =========================================================================
% Figures
% =========================================================================
function makeFigures(figDir, S, L, wells, SRC)
    x = 1:L.nb;
    keys = SRC(2:end,2)'; names = SRC(2:end,1)';
    names = strrep(names, '_', ' ');
    palette = [0.55 0.55 0.55; 0.20 0.45 0.75; 0.85 0.45 0.10; ...
               0.30 0.65 0.30; 0.60 0.30 0.70; 0.75 0.20 0.20; ...
               0.10 0.70 0.70; 0.50 0.35 0.10; 0.90 0.60 0.80];
    panels = {{'corr','Lag-1 increment correlation'}, ...
              {'dip1','Dip rate (>= 1 cell)'}, ...
              {'spike1','Spike rate (>= 1 cell)'}, ...
              {'pi0','P(next frame = 0)'}};
    h = figure('Visible','off','Position',[100 100 1200 850]);
    for p = 1:4
        subplot(2,2,p); hold on;
        f = panels{p}{1};
        hLine = zeros(1, numel(keys));
        for s = 1:numel(keys)
            M = S.(keys{s}).(f);
            med = NaN(1,L.nb);
            for k = 1:L.nb
                c = M(:,k); c = c(isfinite(c));
                if ~isempty(c), med(k) = quantileSimple(c,0.5); end
            end
            hLine(s) = plot(x, med, '-', 'Color', palette(s,:), 'LineWidth', 1.5);
        end
        e = S.data.(f)(1,:);
        q = zeros(2,L.nb);
        for k = 1:L.nb, q(:,k) = pct(S.boot.(f)(:,k))'; end
        hData = errorbar(x, e, e - q(1,:), q(2,:) - e, 'ko');
        set(gca,'XTick',x,'XTickLabel',L.labels); xlabel('origin count');
        title(panels{p}{2}); grid on;
        if p == 1
            plot(x, zeros(size(x)), 'k-');
            legend([hLine hData], [names {'data (95% CI)'}], 'Location','southwest');
        end
    end
    saveFig(h, fullfile(figDir,'T0_signatures_by_count'));

    h = figure('Visible','off','Position',[100 100 1200 380]);
    for xv = 1:3
        subplot(1,3,xv);
        cols5 = (xv-1)*5 + (1:5);
        B = zeros(5, size(SRC,1));
        for s = 1:size(SRC,1)
            B(:,s) = median(S.(SRC{s,2}).inc_share(:,cols5),1)';
        end
        bar(B); set(gca,'XTickLabel',{'<=-2','-1','0','+1','>=+2'});
        title(sprintf('Increments from %d cell(s)', xv)); grid on;
        if xv == 1, legend(strrep(SRC(:,1)','_',' ')); end
    end
    saveFig(h, fullfile(figDir,'T0_increment_classes'));

    zw = find(arrayfun(@(w) any(w.y == 0), wells));
    h = figure('Visible','off','Position',[100 100 1100 700]);
    for k = 1:min(numel(zw),8)
        subplot(2,4,k);
        w = wells(zw(k));
        plot(w.t, w.y, '.-'); hold on;
        plot(w.t(w.y==0), w.y(w.y==0), 'ro');
        title(sprintf('well %d (N0=%d)', w.id, w.N0)); xlabel('h'); ylabel('count');
        xlim([0 min(w.t(end),200)]); grid on;
    end
    saveFig(h, fullfile(figDir,'T0_zero_wells'));
end

function saveFig(h, base)
    set(h,'PaperPositionMode','auto');
    print(h, [base '.png'], '-dpng', '-r150');
    print(h, [base '.pdf'], '-dpdf');
    close(h);
end
