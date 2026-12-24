function results = run_artifact_T1(options)
%RUN_ARTIFACT_T1 Parametric recovery test T1 (Appendix A.9, approved 2026-11-29).
%
%   results = run_artifact_T1(struct('stage','dryrun'))
%   results = run_artifact_T1(struct('stage','timing'))
%   results = run_artifact_T1(struct('stage','pilot'))
%   results = run_artifact_T1(struct('stage','full'))
%   results = run_artifact_T1(struct('stage','secondary'))
%   results = run_artifact_T1(struct('stage','summarize'))
%
% QUESTION
%   When data are simulated on the exact BT-474 design from a process with
%   NO Allee effect plus the calibrated counting error (O_cal_v2), how often
%   does the real-data pipeline return "M05 selected, inverse region, a at
%   its lower bound" (event E_inv), as the real data did?
%
% CELLS (Appendix A.9)
%   D1  N3: linear birth-death (lambda 0.0124, mu 0.0024)     + O_cal_v2  decision
%   D2  N3 with well-level rates r_i (O4)                      + O_cal_v2  decision
%   PW  density-dependent BD with M05 weak drift (C fit)       + O_cal_v2  control
%   PI  density-dependent BD with M05 inverse drift (a = 1)    + O_cal_v2  control
%   S1  N1: M01 diffusion at the Layer-3 fit                   + O0        pipeline check
%   S2  N2: M01 diffusion at gamma = 1/2                       + O_cal_v2  secondary
%   S3  N3-type BD at the variant-1b latent rates              + variant 1b sensitivity
%
% ANALYSES PER REPLICATE (models M01, M04, M05; free gamma)
%   A  all 357 wells, order-2 Ait-Sahalia, zero_policy 'exclude'
%   B  114 wells with N0 in {2,4,10}, same likelihood
%   C  same 114 wells, grouped means/variances (closure, equal weights)
%
% STAGES
%   dryrun     simulate one replicate of every cell, build A/B/C data, no fits
%   timing     one replicate of D1 with all 9 fits; prints time per fit and
%              projected cost of the pilot and the full run
%   pilot      cells D1 D2 PW PI S1, replicates 1-20 (all analyses)
%   full       cells D1 D2 PW PI, replicates 1-100 (C only for 1-50).
%              Replicates already on disk (e.g. from the pilot) are reused:
%              same protocol, same seeds.
%   secondary  cells S1 S2 S3, replicates 1-100 (C only for 1-50)
%   extend     options.cells, replicates options.rep_range (borderline rule)
%
% OTHER OPTIONS
%   use_parfor   true (default) runs replicates in parallel if a pool exists
%   n3_net_rate  net growth rate of the N3 null used by D1 and D2. Default
%                0.0086 h^-1 (decision null, Appendix A.9b): it reproduces the
%                data's mean final count (128.7); the originally approved
%                0.0100 grew to about 200-213. Run 0.0100 only as a tagged
%                sensitivity, e.g. run_tag='r0100'.
%   max_origin   A and B analyses fit only transitions whose starting count is
%                at most this value (default 518, the largest origin in the
%                real data; Appendix A.9c). The grouped C analysis is unchanged.
%   run_tag      write to outputs/artifact/T1_<tag>/ instead, so a variant
%                (for example run_tag='r0086' with n3_net_rate=0.0086) never
%                mixes with the approved run
%   summarize  read every saved replicate and write the CSV summaries and
%              the decision table
%   cutoffA3   (Appendix A.13) for every replicate already saved, re-simulate
%              the same data set (same seed), keep only A-analysis transitions
%              that start at 3 cells or more, and fit M01, M04, M05. Saved in
%              T1_reps_A3/; does not touch the decision replicates. Compares
%              with the real-data T2 value at k = 3 (Delta-AICc 6.70).
%
% OUTPUTS (Phase 2/outputs/artifact/)
%   T1_reps/<cell>_rep<NNN>.mat   one file per replicate (resumable)
%   T1_replicates.csv             one row per fit
%   T1_replicate_events.csv       one row per replicate x analysis
%   T1_cell_summary.csv           frequencies, Wilson CIs, Delta-AICc ranges
%   T1_decision.csv               decision rule of Appendix A.9 / A.9c
%   T1_secondary_fingerprint.csv  A.9d: observed M05 fit vs each cell (descriptive)
%   T1_secondary_ranking.csv      A.9d: cells ranked by how well they reproduce it
%   T1_cutoffA3_summary.csv       A.13: analysis A restricted to origins >= 3
%   T1_settings.csv               s_r, latent and observation parameters
%
% REQUIREMENTS
%   MATLAB R2020b+, Optimization Toolbox (fmincon; fminsearch fallback),
%   Symbolic Math Toolbox (used once by negLogLikAitSahalia to build
%   derivative handles). Parallel Computing Toolbox is optional: replicates
%   run in parfor when options.use_parfor = true and a pool is available.
%
% Uses Phase 2 functions: getModelRegistry, simulateSDE, fitOneModel,
% negLogLikAitSahalia, buildGroupedMomentData, negLogLikGroupedMoments,
% predictGroupedMoments, transformParameters.

    if nargin < 1 || isempty(options), options = struct(); end
    o = applyDefaults(options);
    here = fileparts(mfilename('fullpath'));
    phase2Root = fileparts(fileparts(here));
    for sub = {'models','simulation','likelihood','analysis','data_utils'}
        addpath(fullfile(phase2Root,'code',sub{1}));
    end
    outDir = fullfile(phase2Root,'outputs','artifact');
    if isempty(o.run_tag)
        repDir = fullfile(outDir,'T1_reps');
    else                                          % e.g. a growth-matched variant
        outDir = fullfile(outDir, ['T1_' o.run_tag]);
        repDir = fullfile(outDir,'T1_reps');
    end
    if ~exist(repDir,'dir'), mkdir(repDir); end

    wells = readWells(fullfile(phase2Root,'data','processed','bt474_clean.csv'));
    assert(numel(wells) == 357, 'Expected 357 wells.');
    sr = estimateSr(wells);
    fprintf('T1: 357 wells loaded; s_r = %.4f (from %d wells).\n', sr.s_r, sr.n_wells);

    if strcmp(o.stage,'summarize')
        results = summarize(repDir, outDir, o, sr);
        return
    end

    registry = [];
    if ~o.test_mode
        reg = getModelRegistry('layer3','c');
        ids = {reg.model_id};
        registry = struct('M01',reg(strcmp(ids,'M01')), 'M04',reg(strcmp(ids,'M04')), ...
                          'M05',reg(strcmp(ids,'M05')));
    end

    switch o.stage
        case 'dryrun'
            cells = {'D1','D2','PW','PI','S1','S2','S3'}; reps = 1; doFit = false;
        case 'timing'
            cells = {'D1'}; reps = 1; doFit = true;
        case 'pilot'
            cells = {'D1','D2','PW','PI','S1'}; reps = 1:20; doFit = true;
        case 'full'
            cells = {'D1','D2','PW','PI'}; reps = 1:100; doFit = true;
        case 'secondary'
            cells = {'S1','S2','S3'}; reps = 1:100; doFit = true;
        case 'extend'
            cells = o.cells; reps = o.rep_range; doFit = true;
        case 'cutoffA3'
            results = runCutoffA3(repDir, outDir, wells, sr, o, registry);
            return
        otherwise
            error('run_artifact_T1:stage','Unknown stage %s.', o.stage);
    end
    if ~isempty(o.cells) && ~strcmp(o.stage,'extend'), cells = o.cells; end
    if ~isempty(o.rep_range) && ~strcmp(o.stage,'extend'), reps = o.rep_range; end

    writeSettings(fullfile(outDir,'T1_settings.csv'), o, sr);
    clk = tic;
    results = struct('stage',o.stage,'cells',{cells},'reps',reps,'s_r',sr.s_r);
    if ~doFit
        results.dryrun = dryRun(cells, wells, sr, o, registry);
        return
    end

    jobs = [];
    for c = 1:numel(cells)
        for k = reps
            f = fullfile(repDir, sprintf('%s_rep%03d.mat', cells{c}, k));
            if exist(f,'file') && ~o.overwrite && sameProtocol(f, o, sr), continue; end
            jobs(end+1,:) = [c k]; %#ok<AGROW>
        end
    end
    fprintf('T1: stage %s, %d replicate jobs to run (%d already on disk with the same protocol, reused).\n', ...
        o.stage, size(jobs,1), numel(cells)*numel(reps) - size(jobs,1));

    usePar = o.use_parfor && ~isempty(ver('parallel')) && license('test','Distrib_Computing_Toolbox');
    if usePar && isempty(gcp('nocreate')), parpool; end
    timings = cell(size(jobs,1),1);
    if usePar
        parfor j = 1:size(jobs,1)
            timings{j} = runReplicate(cells{jobs(j,1)}, jobs(j,2), wells, sr, o, registry, repDir); %#ok<PFBNS>
        end
    else
        for j = 1:size(jobs,1)
            timings{j} = runReplicate(cells{jobs(j,1)}, jobs(j,2), wells, sr, o, registry, repDir);
            fprintf('T1: %s rep %d done (%.1f s elapsed).\n', cells{jobs(j,1)}, jobs(j,2), toc(clk));
        end
    end
    results.elapsed_s = toc(clk);
    if strcmp(o.stage,'timing')
        if ~isempty(timings)
            tim = timings{1};
        else                                      % replicate already on disk
            s = load(fullfile(repDir,'D1_rep001.mat'),'rec');
            F = s.rec.fits;
            tim = struct('analysis',{F.analysis},'model',{F.model},'seconds',{F.seconds});
        end
        results.timing = reportTiming(tim, o);
    end
    fprintf('T1: stage %s finished in %.1f min. Run stage ''summarize'' to update the tables.\n', ...
        o.stage, results.elapsed_s/60);
end

% =========================================================================
% Options
% =========================================================================
function o = applyDefaults(o)
    d = struct('stage','dryrun','cells',{{}},'rep_range',[],'seed',20261130, ...
        'use_parfor',true,'overwrite',false,'test_mode',false, ...
        'n_grouped_reps',50, ...
        'n_starts',4,'max_iterations',600,'max_function_evaluations',6000, ...
        'grouped_max_iterations',200,'grouped_max_evaluations',2500, ...
        'ait_order',2,'zero_policy','exclude','state_floor',0.5, ...
        'max_trim_fraction',0.01,'max_standardized_drift',1, ...
        'validity_fraction',0.98,'penalty',1e100,'closure_step_hours',4, ...
        'dt_sim',0.05,'dt_tau_leap',0.25, ...
        'cores_for_projection',8, 'n3_net_rate',0.0086, ...
        'run_tag','', 'max_origin',518, 'a3_min_origin',3);
    f = fieldnames(d);
    for k = 1:numel(f)
        if ~isfield(o,f{k}), o.(f{k}) = d.(f{k}); end
    end
    if ischar(o.cells), o.cells = {o.cells}; end
end

% =========================================================================
% Cell definitions (Appendix A.9)
% =========================================================================
function sp = cellSpec(id, sr, o)
    mu3 = 0.0023706692;                              % O_cal_v2 latent (N3)
    lam3 = mu3 + o.n3_net_rate;                      % decision null (A.9b): r = 0.0086
    ocal = struct('mode','hidden','h',0.04,'rho',1,'g',0.3,'p_m',0, ...
        'sigma_m',0.04,'eps',0.25,'p_u',0,'p_o',0.05,'pi_e',0,'q',0);
    o0 = struct('mode','none','h',0,'rho',1,'g',0,'p_m',0, ...
        'sigma_m',0,'eps',1,'p_u',0,'p_o',0,'pi_e',0,'q',0);
    v1b = struct('mode','mitotic','h',0,'rho',0.2,'g',0,'p_m',0.4, ...
        'sigma_m',0.1,'eps',0.25,'p_u',0,'p_o',0.05,'pi_e',0.001,'q',0);
    sp = struct('id',id,'latent','','lambda',NaN,'mu',NaN,'s_r',0, ...
        'drift',[],'theta',[],'obs',ocal,'role','');
    switch id
        case 'D1'
            sp.latent = 'bd'; sp.lambda = lam3; sp.mu = mu3; sp.role = 'decision';
        case 'D2'
            sp.latent = 'bd'; sp.lambda = lam3; sp.mu = mu3; sp.s_r = sr.s_r; sp.role = 'decision';
        case 'PW'
            sp.latent = 'ddbd'; sp.mu = mu3; sp.role = 'control_weak';
            sp.drift = struct('r',0.010978662,'A',-23.249357,'a',38.881112);
        case 'PI'
            sp.latent = 'ddbd'; sp.mu = mu3; sp.role = 'control_inverse';
            sp.drift = struct('r',0.0086473165,'A',-4.6287692,'a',1);
        case 'S1'
            sp.latent = 'diff'; sp.theta = [0.010009442 0.20534833 0.65498841];
            sp.obs = o0; sp.role = 'pipeline_check';
        case 'S2'
            sp.latent = 'diff'; sp.theta = [0.0075026082 0.33898864 0.5];
            sp.role = 'secondary_null';
        case 'S3'
            sp.latent = 'bd'; sp.lambda = 0.016067804; sp.mu = 0.0060583637;
            sp.obs = v1b; sp.role = 'sensitivity_1b';
        otherwise
            error('run_artifact_T1:cell','Unknown cell %s.', id);
    end
end

function idx = cellIndex(id)
    idx = find(strcmp({'D1','D2','PW','PI','S1','S2','S3'}, id));
end

% =========================================================================
% One replicate: simulate, build data, fit, classify, save
% =========================================================================
function tim = runReplicate(cellId, rep, wells, sr, o, registry, repDir)
    sp = cellSpec(cellId, sr, o);
    seed = o.seed + 100000*cellIndex(cellId) + rep;
    Y = simulateCell(sp, wells, seed, o, registry);
    [transA, transB, trajB, nRemoved] = buildAnalysisData(Y, wells, o.max_origin);
    doC = rep <= o.n_grouped_reps;
    rec = struct('cell',cellId,'rep',rep,'seed',seed,'role',sp.role, ...
        'protocol',protocolStamp(o, sr), ...
        'n_transitions_A',numel(transA.x_from),'n_transitions_B',numel(transB.x_from), ...
        'n_zero_endpoints_A',sum(transA.x_to == 0), ...
        'n_removed_out_of_range_A',nRemoved(1),'n_removed_out_of_range_B',nRemoved(2), ...
        'fits',[],'events',[]);
    fits = [];
    tim = struct('analysis',{},'model',{},'seconds',{});
    models = {'M01','M04','M05'};
    for an = {'A','B','C'}
        if strcmp(an{1},'C') && ~doC, continue; end
        for m = 1:3
            model = registry.(models{m});
            t0 = tic;
            switch an{1}
                case 'A', f = fitTransition(model, transA, o, models{m});
                case 'B', f = fitTransition(model, transB, o, models{m});
                case 'C', f = fitGrouped(model, trajB, o, models{m});
            end
            f.analysis = an{1};
            tim(end+1) = struct('analysis',an{1},'model',models{m},'seconds',toc(t0)); %#ok<AGROW>
            fits = [fits; f]; %#ok<AGROW>
        end
    end
    rec.fits = fits;
    rec.events = classifyReplicate(fits, sp);
    saveRep(fullfile(repDir, sprintf('%s_rep%03d.mat', cellId, rep)), rec);
end

function P = protocolStamp(o, sr)
% Settings that change what a replicate means. A saved replicate is reused
% only if its stamp matches; otherwise it is recomputed and overwritten
% (e.g. the timing replicate made at n3_net_rate = 0.0100).
    P = struct('version','A.9c','n3_net_rate',o.n3_net_rate,'s_r',round(sr.s_r*1e6)/1e6, ...
        'n_starts',o.n_starts,'seed',o.seed,'max_origin',o.max_origin);
end

function tf = sameProtocol(file, o, sr)
    tf = false;
    try
        s = load(file, 'rec');
        if isfield(s.rec, 'protocol')
            tf = isequal(s.rec.protocol, protocolStamp(o, sr));
        end
    catch
    end
end

function saveRep(file, rec) %#ok<INUSD>
    save(file, 'rec');
end

% =========================================================================
% Simulation
% =========================================================================
function Y = simulateCell(sp, wells, seed, o, registry)
    rng(seed, 'twister');
    switch sp.latent
        case 'bd'
            nW = numel(wells);
            lam = sp.lambda*ones(nW,1);
            if sp.s_r > 0
                r = sp.lambda - sp.mu;
                ri = exp(log(r) + sp.s_r*randn(nW,1));
                lam = sp.mu + ri;
            end
            X = simulateBD(wells, lam, sp.mu);
        case 'ddbd'
            X = simulateDDBD(wells, sp.drift, sp.mu, o.dt_tau_leap);
        case 'diff'
            X = simulateDiffusion(wells, sp.theta, o.dt_sim, seed, registry);
    end
    Y = observeMatrix(X, sp.obs);
end

function out = simulateBD(wells, lam, mu)
% Exact linear birth-death on the well design; lam may differ by well.
    nW = numel(wells);
    nObs = arrayfun(@(w) numel(w.t), wells);
    X = [wells.N0]'; X = X(:);
    out = NaN(max(nObs), nW);
    out(1,:) = X';
    for j = 2:max(nObs)
        active = find(nObs >= j);
        dtj = arrayfun(@(i) wells(i).t(j) - wells(i).t(j-1), active);
        for s = unique(dtj(:))'
            ii = active(dtj == s);
            X(ii) = bdStep(X(ii), lam(ii), mu, s);
        end
        out(j, active) = X(active)';
    end
end

function Xn = bdStep(X, lam, mu, t)
% Exact linear birth-death transition (Kendall), per-well birth rate.
    X = X(:); lam = lam(:);
    e = exp((lam - mu)*t);
    alpha = mu*(e - 1)./(lam.*e - mu);
    beta = lam.*(e - 1)./(lam.*e - mu);
    owner = repelemCompat((1:numel(X))', X);
    surv = rand(numel(owner),1) > alpha(owner);
    owner = owner(surv);
    bo = beta(owner);
    extra = zeros(size(owner));
    pos = bo > 0;
    extra(pos) = floor(log(rand(sum(pos),1)) ./ log(bo(pos)));
    Xn = accumarray(owner, 1 + extra, [numel(X) 1]);
end

function out = simulateDDBD(wells, dr, mu, dtLeap)
% Density-dependent birth-death, binomial tau-leaping:
% per-capita birth lambda(x) = mu + r (x - A)/(x + a), death mu.
    nW = numel(wells);
    nObs = arrayfun(@(w) numel(w.t), wells);
    X = [wells.N0]'; X = X(:);
    out = NaN(max(nObs), nW);
    out(1,:) = X';
    pDeath = 1 - exp(-mu*dtLeap);
    for j = 2:max(nObs)
        active = find(nObs >= j);
        tspan = wells(active(1)).t(j) - wells(active(1)).t(j-1);
        nSub = max(1, round(tspan/dtLeap));
        for s = 1:nSub
            x = X(active);
            lamX = max(mu + dr.r*(x - dr.A)./(x + dr.a), 0);
            pBirth = 1 - exp(-lamX*dtLeap);
            b = binomialVec(x, pBirth);
            d = binomialVec(x, pDeath*ones(size(x)));
            X(active) = max(x + b - d, 0);
        end
        out(j, active) = X(active)';
    end
end

function out = simulateDiffusion(wells, theta, dt, seed, registry)
% M01 diffusion via the Phase 2 simulator (Euler-Maruyama, absorbing zero),
% rounded to integer counts at the observation times.
    tmax = max(arrayfun(@(w) w.t(end), wells));
    tgrid = (0:dt:tmax)';
    x0 = [wells.N0];
    m = registry.M01;
    res = simulateSDE(m.drift_handle, m.diffusion_handle, [], [], x0, tgrid, ...
        theta, numel(wells), 'EM', seed, 'absorb_zero', struct());
    P = res.paths;
    nObs = arrayfun(@(w) numel(w.t), wells);
    out = NaN(max(nObs), numel(wells));
    for i = 1:numel(wells)
        k = round(wells(i).t/dt) + 1;
        out(1:nObs(i), i) = max(round(P(k,i)), 0);
    end
end

% =========================================================================
% Observation model (identical to run_artifact_T0.m, Appendix A.5)
% =========================================================================
function Y = observeMatrix(X, par)
    [nT, nW] = size(X);
    M = zeros(nT, nW);
    if ~strcmp(par.mode, 'none')
        m = zeros(1, nW);
        for k = 2:nT
            xk = X(k,:); ok = ~isnan(xk); xk(~ok) = 0;
            m = m - binomialDraw(m(:), par.rho)';
            m = min(m, xk);
            if strcmp(par.mode, 'hidden')
                vis = xk - m;
                ev = binomialDraw(vis(:), par.h)';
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
                m = min(m, floor(xk/2));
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
            Y(k, D & valid(k,:)) = 0;
        end
    end
end

function B = binomialDraw(X, p)
    B = binomialVec(X, p*ones(size(X)));
end

function B = binomialVec(X, p)
% Binomial(X, p) elementwise; exact for X <= 30, normal approximation above.
    X = X(:); p = p(:);
    B = zeros(size(X));
    if all(p <= 0) || isempty(X), return; end
    small = X <= 30 & p > 0;
    if any(small)
        Xs = X(small); ps = p(small);
        owner = repelemCompat((1:numel(Xs))', Xs);
        hit = rand(numel(owner),1) < ps(owner);
        B(small) = accumarray(owner(hit), 1, [numel(Xs) 1]);
    end
    big = X > 30 & p > 0;
    if any(big)
        mB = X(big).*p(big); sB = sqrt(X(big).*p(big).*(1 - p(big)));
        B(big) = min(max(round(mB + sB.*randn(sum(big),1)), 0), X(big));
    end
end

function K = poissonDraw(n, m)
    K = zeros(n,1);
    if m <= 0, return; end
    U = rand(n,1);
    p = exp(-m); F = p; k = 0;
    active = U > F;
    while any(active) && k < 50
        k = k + 1; p = p*m/k; F = F + p;
        K(active) = k; active = U > F;
    end
end

function v = repelemCompat(vals, counts)
    counts = counts(:); vals = vals(:);
    v = zeros(sum(counts),1);
    e = cumsum(counts); s = e - counts + 1;
    for k = find(counts > 0)'
        v(s(k):e(k)) = vals(k);
    end
end

% =========================================================================
% Analysis data (same construction as the real-data pipeline)
% =========================================================================
function [transA, transB, trajB, nRemoved] = buildAnalysisData(Y, wells, maxOrigin)
% Positive-origin 4-h transitions as in the real-data pipeline. Appendix
% A.9c: A and B keep only origins <= maxOrigin (the real data's range).
    x0 = []; x1 = []; dt = []; n0 = [];
    trajB = struct('N0',{},'time',{},'cellnum',{});
    for i = 1:numel(wells)
        n = numel(wells(i).t);
        y = Y(1:n, i);
        t = wells(i).t(:);
        k = find(y(1:end-1) > 0);                 % positive origins only
        x0 = [x0; y(k)]; x1 = [x1; y(k+1)]; dt = [dt; t(k+1) - t(k)]; %#ok<AGROW>
        n0 = [n0; wells(i).N0*ones(numel(k),1)]; %#ok<AGROW>
        if ismember(wells(i).N0, [2 4 10])
            trajB(end+1) = struct('N0',wells(i).N0,'time',t,'cellnum',y); %#ok<AGROW>
        end
    end
    if nargin < 3 || isempty(maxOrigin), maxOrigin = Inf; end
    inRange = x0 <= maxOrigin;
    nRemoved = [sum(~inRange), sum(~inRange & ismember(n0, [2 4 10]))];
    x0 = x0(inRange); x1 = x1(inRange); dt = dt(inRange); n0 = n0(inRange);
    transA = struct('x_from',x0,'x_to',x1,'dt_hours',dt);
    inB = ismember(n0, [2 4 10]);
    transB = struct('x_from',x0(inB),'x_to',x1(inB),'dt_hours',dt(inB));
end

% =========================================================================
% Fitting
% =========================================================================
function S = startPoints(modelId)
% Prespecified starts (Appendix A.9): real-data A fit, real-data C fit,
% and two alternatives. Parameter order: M01 [r tau gamma],
% M04 [r a tau gamma], M05 [r A a tau gamma].
    switch modelId
        case 'M01'
            S = [0.0100094 0.205348 0.654988; 0.0078493 0.062222 0.628815; ...
                 0.01 0.15 0.5; 0.01 0.30 0.9];
        case 'M04'
            S = [0.0100094 1e-6 0.205348 0.654988; 0.0086815 0.960321 0.066756 0.575814; ...
                 0.01 5 0.2 0.6; 0.01 30 0.1 0.55];
        case 'M05'
            S = [0.0086473 -4.62877 1e-6 0.208074 0.652283; ...
                 0.0109787 -23.2494 38.8811 0.0771052 0.513076; ...
                 0.0086 -4.63 1 0.2 0.65; 0.01 0 5 0.2 0.6];
    end
end

function f = fitTransition(model, trans, o, modelId)
    S = startPoints(modelId);
    S = S(1:min(o.n_starts, size(S,1)), :);
    fo = struct('likelihood','aitsahalia','ait_order',o.ait_order, ...
        'n_starts',size(S,1),'start_points',S,'seed',o.seed, ...
        'use_fmincon',true,'fallback_on_error',true,'display','off', ...
        'max_iterations',o.max_iterations, ...
        'max_function_evaluations',o.max_function_evaluations, ...
        'optimality_tolerance',1e-8,'step_tolerance',1e-10, ...
        'function_tolerance',1e-8,'ordering_gap',1e-8,'penalty',o.penalty, ...
        'zero_policy',o.zero_policy,'state_floor',o.state_floor, ...
        'max_trim_fraction',o.max_trim_fraction, ...
        'max_standardized_drift',o.max_standardized_drift);
    t0 = tic;
    try
        fit = fitOneModel(model, trans, fo);
        d = fit.likelihood_details;
        valid = fit.converged && fit.nll < o.penalty && ...
            d.max_standardized_drift < o.validity_fraction*o.max_standardized_drift && ...
            d.trim_fraction <= o.max_trim_fraction && isempty(d.failure_reason);
        f = packFit(modelId, fit.parameters, fit.nll, fit.AICc, fit.k, ...
            fit.n_transitions, fit.converged, valid, toc(t0), '');
    catch ME
        f = packFit(modelId, NaN(1,size(S,2)), Inf, Inf, size(S,2), ...
            numel(trans.x_from), false, false, toc(t0), ME.message);
    end
end

function f = fitGrouped(model, trajB, o, modelId)
    S = startPoints(modelId);
    S = S([2 1 3 4], :);                          % C fit first
    S = S(1:min(o.n_starts, size(S,1)), :);
    t0 = tic;
    try
        momentData = buildGroupedMomentData(trajB, struct('initial_conditions',[2 4 10]));
        go = struct('weight_mean',1,'weight_variance',1,'penalty',o.penalty, ...
            'prediction_options',struct('method','closure', ...
            'closure_step_hours',o.closure_step_hours));
        obj = @(th) safeGrouped(th, momentData, model, go, o.penalty);
        lb = double(model.lower_bounds(:).'); ub = double(model.upper_bounds(:).');
        useF = ~isempty(which('fmincon'));
        best = Inf; bestTh = S(1,:); bestFlag = -99;
        for s = 1:size(S,1)
            th0 = min(max(S(s,:), lb), ub);
            try
                if useF
                    so = optimoptions('fmincon','Algorithm','sqp','Display','off', ...
                        'MaxIterations',o.grouped_max_iterations, ...
                        'MaxFunctionEvaluations',o.grouped_max_evaluations, ...
                        'OptimalityTolerance',1e-6,'StepTolerance',1e-9, ...
                        'FunctionTolerance',1e-7);
                    [th, v, flag] = fmincon(obj, th0, [], [], [], [], lb, ub, [], so);
                else
                    tro = struct('ordered_pairs',zeros(0,2),'ordering_gap',1e-8);
                    z0 = transformParameters(th0, lb, ub, 'to_unbounded', tro);
                    fun = @(z) obj(transformParameters(z, lb, ub, 'to_bounded', tro));
                    so = optimset('Display','off','MaxIter',o.grouped_max_iterations, ...
                        'MaxFunEvals',o.grouped_max_evaluations,'TolX',1e-9,'TolFun',1e-7);
                    [z, v, flag] = fminsearch(fun, z0, so);
                    th = transformParameters(z, lb, ub, 'to_bounded', tro);
                end
            catch
                th = th0; v = o.penalty; flag = -99;
            end
            if v < best, best = v; bestTh = th; bestFlag = flag; end
        end
        [nll, det] = negLogLikGroupedMoments(bestTh, momentData, model, go);
        k = model.number_of_parameters; n = det.n_components;
        AIC = 2*k + 2*nll;
        if n > k + 1, AICc = AIC + 2*k*(k+1)/(n - k - 1); else, AICc = Inf; end
        conv = bestFlag > 0 && nll < o.penalty;
        f = packFit(modelId, bestTh, nll, AICc, k, n, conv, conv && isfinite(nll), toc(t0), '');
    catch ME
        f = packFit(modelId, NaN(1,size(S,2)), Inf, Inf, size(S,2), NaN, false, false, ...
            toc(t0), ME.message);
    end
end

function v = safeGrouped(th, momentData, model, go, penalty)
    try
        v = negLogLikGroupedMoments(th, momentData, model, go);
        if ~isfinite(v) || ~isreal(v), v = penalty; end
    catch
        v = penalty;
    end
end

function f = packFit(modelId, th, nll, AICc, k, n, conv, valid, secs, err)
    p = struct('r',NaN,'A',NaN,'a',NaN,'tau',NaN,'gamma',NaN);
    th = th(:)';
    switch modelId
        case 'M01', if numel(th) == 3, p.r = th(1); p.tau = th(2); p.gamma = th(3); end
        case 'M04', if numel(th) == 4, p.r = th(1); p.a = th(2); p.tau = th(3); p.gamma = th(4); end
        case 'M05', if numel(th) == 5, p.r = th(1); p.A = th(2); p.a = th(3); p.tau = th(4); p.gamma = th(5); end
    end
    f = struct('analysis','','model',modelId,'r',p.r,'A',p.A,'a',p.a,'tau',p.tau, ...
        'gamma',p.gamma,'nll',nll,'AICc',AICc,'k',k,'n_obs',n,'converged',conv, ...
        'valid',valid,'seconds',secs,'error',err);
end

% =========================================================================
% Events (Appendix A.9)
% =========================================================================
function region = m05Region(A, a)
    if ~isfinite(A) || ~isfinite(a), region = 'none_fit'; return; end
    if A > 1e-6, region = 'strong';
    elseif A + a > 1e-6, region = 'weak';
    elseif abs(A + a) <= 1e-6, region = 'none';
    else, region = 'inverse';
    end
end

function E = classifyReplicate(fits, sp) %#ok<INUSD>
    E = struct('analysis',{},'best_model',{},'m05_valid',{},'m05_region',{}, ...
        'a_at_bound',{},'E_inv',{},'inverse_best',{},'E_weak',{},'delta_AICc',{}, ...
        'n_invalid',{},'gamma_M01',{},'gamma_M05',{});
    for an = {'A','B','C'}
        F = fits(strcmp({fits.analysis}, an{1}));
        if isempty(F), continue; end
        g = @(id) F(strcmp({F.model}, id));
        m1 = g('M01'); m4 = g('M04'); m5 = g('M05');
        aic = [m1.AICc m4.AICc m5.AICc];
        okv = [m1.valid m4.valid m5.valid];
        aicV = aic; aicV(~okv) = Inf;
        [~, ib] = min(aicV);
        names = {'M01','M04','M05'};
        if all(~isfinite(aicV)), best = 'none_valid'; else, best = names{ib}; end
        reg5 = m05Region(m5.A, m5.a);
        aBound = isfinite(m5.a) && m5.a <= 1e-6 + 1e-4;
        m5best = m5.valid && strcmp(best,'M05');
        Einv = m5best && strcmp(reg5,'inverse') && aBound;
        invBest = m5best && strcmp(reg5,'inverse');
        Eweak = false;
        if strcmp(best,'M04') && m4.a > 1e-6 + 1e-4 && m4.AICc < m1.AICc, Eweak = true; end
        if strcmp(best,'M05') && strcmp(reg5,'weak') && m5.AICc < m1.AICc, Eweak = true; end
        E(end+1) = struct('analysis',an{1},'best_model',best,'m05_valid',m5.valid, ...
            'm05_region',reg5,'a_at_bound',aBound,'E_inv',Einv,'inverse_best',invBest, ...
            'E_weak',Eweak,'delta_AICc',m1.AICc - m5.AICc,'n_invalid',sum(~okv), ...
            'gamma_M01',m1.gamma,'gamma_M05',m5.gamma); %#ok<AGROW>
    end
end

% =========================================================================
% Summaries and decision
% =========================================================================
function results = summarize(repDir, outDir, o, sr) %#ok<INUSD>
    files = dir(fullfile(repDir, '*_rep*.mat'));
    assert(~isempty(files), 'No replicate files in %s.', repDir);
    recs = cell(numel(files),1);
    for k = 1:numel(files)
        s = load(fullfile(files(k).folder, files(k).name), 'rec');
        recs{k} = s.rec;
    end
    % one row per fit
    fid = fopen(fullfile(outDir,'T1_replicates.csv'),'w');
    fprintf(fid,'cell,rep,analysis,model,valid,converged,nll,AICc,k,n_obs,r,A,a,tau,gamma,seconds,error\n');
    for k = 1:numel(recs)
        R = recs{k};
        for f = R.fits(:)'
            fprintf(fid,'%s,%d,%s,%s,%d,%d,%.10g,%.10g,%d,%g,%.8g,%.8g,%.8g,%.8g,%.8g,%.2f,"%s"\n', ...
                R.cell, R.rep, f.analysis, f.model, f.valid, f.converged, f.nll, f.AICc, ...
                f.k, f.n_obs, f.r, f.A, f.a, f.tau, f.gamma, f.seconds, strrep(f.error,'"',''''));
        end
    end
    fclose(fid);
    % one row per replicate x analysis
    rows = struct('cell',{},'rep',{},'analysis',{},'E_inv',{},'inverse_best',{}, ...
        'E_weak',{},'delta',{},'best',{},'region',{},'a_bound',{},'m05_valid',{}, ...
        'n_invalid',{},'g1',{},'g5',{});
    fid = fopen(fullfile(outDir,'T1_replicate_events.csv'),'w');
    fprintf(fid,'cell,rep,analysis,best_model,m05_valid,m05_region,a_at_bound,E_inv,inverse_best,E_weak,delta_AICc_M01_minus_M05,n_invalid,gamma_M01,gamma_M05\n');
    for k = 1:numel(recs)
        R = recs{k};
        for e = R.events(:)'
            fprintf(fid,'%s,%d,%s,%s,%d,%s,%d,%d,%d,%d,%.6g,%d,%.6g,%.6g\n', R.cell, R.rep, ...
                e.analysis, e.best_model, e.m05_valid, e.m05_region, e.a_at_bound, e.E_inv, ...
                e.inverse_best, e.E_weak, e.delta_AICc, e.n_invalid, e.gamma_M01, e.gamma_M05);
            rows(end+1) = struct('cell',R.cell,'rep',R.rep,'analysis',e.analysis, ...
                'E_inv',e.E_inv,'inverse_best',e.inverse_best,'E_weak',e.E_weak, ...
                'delta',e.delta_AICc,'best',e.best_model,'region',e.m05_region, ...
                'a_bound',e.a_at_bound,'m05_valid',e.m05_valid,'n_invalid',e.n_invalid, ...
                'g1',e.gamma_M01,'g5',e.gamma_M05); %#ok<AGROW>
        end
    end
    fclose(fid);
    % cell x analysis summary
    obsDelta = struct('A',170.709403,'B',107.502095,'C',NaN);
    cellsAll = unique({rows.cell});
    fid = fopen(fullfile(outDir,'T1_cell_summary.csv'),'w');
    fprintf(fid,['cell,analysis,n_reps,invalid_share,freq_E_inv,E_inv_ci_low,E_inv_ci_high,' ...
        'freq_M05_best,freq_inverse_best,freq_a_at_bound,freq_E_weak,E_weak_ci_low,E_weak_ci_high,' ...
        'delta_q025,delta_median,delta_q975,observed_delta,observed_inside_range,observed_at_or_below_q975,' ...
        'gamma_M01_median,gamma_M05_median\n']);
    summ = struct();
    for c = cellsAll
        for an = {'A','B','C'}
            S = rows(strcmp({rows.cell}, c{1}) & strcmp({rows.analysis}, an{1}));
            if isempty(S), continue; end
            n = numel(S);
            inv = sum([S.n_invalid] > 0) / n;
            [pE, lE, hE] = wilson(sum([S.E_inv]), n);
            [pW, lW, hW] = wilson(sum([S.E_weak]), n);
            d = [S.delta]; d = d(isfinite(d));
            if isempty(d), q = [NaN NaN NaN]; else, q = quantiles(d, [0.025 0.5 0.975]); end
            od = obsDelta.(an{1});
            inside = isfinite(od) && od >= q(1) && od <= q(3);      % two-sided (A.9)
            reach = isfinite(od) && od <= q(3);                     % one-sided (A.9c)
            fprintf(fid,'%s,%s,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4g,%.4g,%.4g,%.4g,%d,%d,%.4f,%.4f\n', ...
                c{1}, an{1}, n, inv, pE, lE, hE, mean(strcmp({S.best},'M05')), ...
                mean([S.inverse_best]), mean([S.a_bound]), pW, lW, hW, q(1), q(2), q(3), ...
                od, inside, reach, medianOmit([S.g1]), medianOmit([S.g5]));
            summ.(c{1}).(an{1}) = struct('n',n,'invalid',inv,'pE',pE,'lE',lE,'hE',hE, ...
                'pW',pW,'inside',inside,'reach',reach,'pInvBest',mean([S.inverse_best]));
        end
    end
    fclose(fid);
    fp = secondaryFingerprint(recs, outDir);
    if exist(fullfile(outDir,'T1_reps_A3'),'dir'), summarizeA3(outDir); end
    results = struct('summary',summ,'decision',decide(summ, outDir),'fingerprint',fp);
end

function results = runCutoffA3(repDir, outDir, wells, sr, o, registry)
% Appendix A.13: refit analysis A on origins >= 3 for every saved replicate.
    a3Dir = fullfile(outDir,'T1_reps_A3');
    if ~exist(a3Dir,'dir'), mkdir(a3Dir); end
    files = dir(fullfile(repDir,'*_rep*.mat'));
    jobs = {};
    for k = 1:numel(files)
        tok = regexp(files(k).name,'^(\w+)_rep(\d+)\.mat$','tokens','once');
        if isempty(tok), continue; end
        if ~isempty(o.cells) && ~ismember(tok{1}, o.cells), continue; end
        if ~sameProtocol(fullfile(repDir, files(k).name), o, sr), continue; end
        out = fullfile(a3Dir, files(k).name);
        if exist(out,'file') && ~o.overwrite, continue; end
        jobs(end+1,:) = {tok{1}, str2double(tok{2}), fullfile(repDir, files(k).name), out}; %#ok<AGROW>
    end
    fprintf('T1 cutoffA3: %d replicates to refit (origins >= %d).\n', size(jobs,1), o.a3_min_origin);
    usePar = o.use_parfor && ~isempty(ver('parallel')) && license('test','Distrib_Computing_Toolbox');
    if usePar && isempty(gcp('nocreate')), parpool; end
    clk = tic;
    if usePar
        parfor j = 1:size(jobs,1)
            runA3Replicate(jobs(j,:), wells, sr, o, registry); %#ok<PFBNS>
        end
    else
        for j = 1:size(jobs,1)
            runA3Replicate(jobs(j,:), wells, sr, o, registry);
            fprintf('T1 cutoffA3: %s rep %d done (%.1f min).\n', jobs{j,1}, jobs{j,2}, toc(clk)/60);
        end
    end
    summarizeA3(outDir);
    results = struct('n_jobs',size(jobs,1),'elapsed_min',toc(clk)/60);
end

function runA3Replicate(job, wells, sr, o, registry)
    cellId = job{1}; rep = job{2};
    s = load(job{3}, 'rec'); R = s.rec;
    sp = cellSpec(cellId, sr, o);
    seed = o.seed + 100000*cellIndex(cellId) + rep;
    assert(seed == R.seed, 'Seed mismatch for %s rep %d.', cellId, rep);
    Y = simulateCell(sp, wells, seed, o, registry);
    transA = buildAnalysisData(Y, wells, o.max_origin);
    regenOK = numel(transA.x_from) == R.n_transitions_A;    % same data as the decision run
    keep = transA.x_from >= o.a3_min_origin;
    tr = struct('x_from',transA.x_from(keep),'x_to',transA.x_to(keep),'dt_hours',transA.dt_hours(keep));
    models = {'M01','M04','M05'};
    fits = [];
    for m = 1:3
        f = fitTransition(registry.(models{m}), tr, o, models{m});
        f.analysis = 'A3';
        fits = [fits; f]; %#ok<AGROW>
    end
    aic = [fits.AICc]; v = [fits.valid]; aicV = aic; aicV(~v) = Inf;
    [mn, ib] = min(aicV);
    if isfinite(mn), best = models{ib}; else, best = 'none_valid'; end
    m5 = fits(3);
    reg5 = m05Region(m5.A, m5.a);
    rec3 = struct('cell',cellId,'rep',rep,'seed',seed,'min_origin',o.a3_min_origin, ...
        'n_transitions',numel(tr.x_from),'regenerated_matches',regenOK,'fits',fits, ...
        'best_model',best,'m05_valid',m5.valid,'m05_region',reg5, ...
        'inverse_best',m5.valid && strcmp(best,'M05') && strcmp(reg5,'inverse'), ...
        'a_at_bound',isfinite(m5.a) && m5.a <= 1e-6 + 1e-4, ...
        'delta_AICc',aicV(1) - aicV(3),'gamma_M05',m5.gamma,'n_invalid',sum(~v));
    saveA3(job{4}, rec3);
end

function saveA3(file, rec3) %#ok<INUSD>
    save(file, 'rec3');
end

function summarizeA3(outDir)
% Real-data T2 value at k = 3: Delta-AICc(M01 - M05) = 6.70, M05 inverse.
    obsDelta = 6.70;
    files = dir(fullfile(outDir,'T1_reps_A3','*_rep*.mat'));
    if isempty(files), return; end
    R = cell(numel(files),1);
    for k = 1:numel(files)
        s = load(fullfile(files(k).folder, files(k).name), 'rec3'); R{k} = s.rec3;
    end
    cells = unique(cellfun(@(r) r.cell, R, 'UniformOutput', false));
    fid = fopen(fullfile(outDir,'T1_cutoffA3_summary.csv'),'w');
    fprintf(fid,['cell,n_reps,regenerated_match_share,invalid_share,freq_M05_best,freq_inverse_best,' ...
        'inv_ci_low,inv_ci_high,freq_a_at_bound,delta_q025,delta_median,delta_q975,' ...
        'observed_delta_k3,observed_inside_range,observed_at_or_below_q975,share_delta_gt_6,gamma_M05_median\n']);
    for c = cells(:)'
        S = R(cellfun(@(r) strcmp(r.cell, c{1}), R));
        S = [S{:}];
        n = numel(S);
        [pI, lI, hI] = wilson(sum([S.inverse_best]), n);
        d = [S.delta_AICc]; d = d(isfinite(d));
        if isempty(d), q = [NaN NaN NaN]; else, q = quantiles(d, [0.025 0.5 0.975]); end
        fprintf(fid,'%s,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.4g,%.4g,%.4g,%.2f,%d,%d,%.3f,%.4f\n', ...
            c{1}, n, mean([S.regenerated_matches]), mean([S.n_invalid] > 0), ...
            mean(strcmp({S.best_model},'M05')), pI, lI, hI, mean([S.a_at_bound]), ...
            q(1), q(2), q(3), obsDelta, obsDelta >= q(1) && obsDelta <= q(3), obsDelta <= q(3), ...
            mean(d > 6), medianOmit([S.gamma_M05]));
    end
    fclose(fid);
end

function fp = secondaryFingerprint(recs, outDir)
% Appendix A.9d: descriptive secondary analysis, no role in the decision.
% For each cell and analysis, compare the real-data M05 fit (r, A, log10 a,
% gamma) and Delta-AICc (M01 - M05) with the distribution over replicates
% (valid M05 fits only), and rank the cells by how well they reproduce the
% whole set of fitted values.
    obs.A = struct('r',0.0086473165,'A',-4.6287692,'log10a',-6,'gamma',0.65228347,'delta',170.709403);
    obs.B = struct('r',0.0075156679,'A',-5.7043193,'log10a',-6,'gamma',0.62598552,'delta',107.502095);
    obs.C = struct('r',0.010978662,'A',-23.249357,'log10a',log10(38.881112),'gamma',0.51307641,'delta',620.126063);
    stats = {'r','A','log10a','gamma','delta'};
    cellsAll = unique(cellfun(@(R) R.cell, recs, 'UniformOutput', false));
    fid = fopen(fullfile(outDir,'T1_secondary_fingerprint.csv'),'w');
    fprintf(fid,'cell,analysis,statistic,n_valid,q025,median,q975,observed,observed_inside_95,robust_z\n');
    rk = struct('cell',{},'analysis',{},'n_inside',{},'mean_abs_z',{},'n_stats',{}, ...
        'n_run',{},'n_valid',{},'interpretable',{});
    for c = cellsAll(:)'
        for an = {'A','B','C'}
            V = struct('r',[],'A',[],'log10a',[],'gamma',[],'delta',[]);
            nRun = 0;
            for k = 1:numel(recs)
                R = recs{k};
                if ~strcmp(R.cell, c{1}), continue; end
                F = R.fits(strcmp({R.fits.analysis}, an{1}) & strcmp({R.fits.model}, 'M05'));
                E = R.events(strcmp({R.events.analysis}, an{1}));
                if isempty(F), continue; end
                nRun = nRun + 1;
                if ~F(1).valid, continue; end
                V.r(end+1) = F(1).r; V.A(end+1) = F(1).A; V.log10a(end+1) = log10(F(1).a);
                V.gamma(end+1) = F(1).gamma;
                if ~isempty(E), V.delta(end+1) = E(1).delta_AICc; else, V.delta(end+1) = NaN; end
            end
            if isempty(V.r), continue; end
            nIn = 0; zs = [];
            for q = 1:numel(stats)
                v = V.(stats{q}); v = v(isfinite(v));
                if isempty(v), continue; end
                qq = quantiles(v, [0.025 0.5 0.975]);
                o = obs.(an{1}).(stats{q});
                tol = 1e-9*max(1, abs(o));
                inside = o >= qq(1) - tol && o <= qq(3) + tol;
                halfw = (qq(3) - qq(1))/2;
                if halfw > tol
                    z = (o - qq(2))/(halfw/1.959964);
                elseif abs(o - qq(2)) <= tol
                    z = 0;
                else
                    z = Inf;
                end
                nIn = nIn + inside; zs(end+1) = abs(z); %#ok<AGROW>
                fprintf(fid,'%s,%s,%s,%d,%.6g,%.6g,%.6g,%.6g,%d,%.4g\n', c{1}, an{1}, stats{q}, ...
                    numel(v), qq(1), qq(2), qq(3), o, inside, z);
            end
            zf = zs(isfinite(zs));
            mz = Inf; if numel(zf) == numel(zs) && ~isempty(zs), mz = mean(zs); end
            rk(end+1) = struct('cell',c{1},'analysis',an{1},'n_inside',nIn, ...
                'mean_abs_z',mz,'n_stats',numel(zs),'n_run',nRun,'n_valid',numel(V.r), ...
                'interpretable',numel(V.r) >= 0.8*nRun); %#ok<AGROW>
        end
    end
    fclose(fid);
    fid = fopen(fullfile(outDir,'T1_secondary_ranking.csv'),'w');
    fprintf(fid,'analysis,rank,cell,n_statistics_inside_95,n_statistics,mean_abs_robust_z,n_replicates,n_valid_M05,interpretable\n');
    for an = {'A','B','C'}
        S = rk(strcmp({rk.analysis}, an{1}));
        if isempty(S), continue; end
        key = [-[S.n_inside]' [S.mean_abs_z]'];
        [~, ord] = sortrows(key, [1 2]);
        for j = 1:numel(ord)
            s = S(ord(j));
            fprintf(fid,'%s,%d,%s,%d,%d,%.4g,%d,%d,%d\n', an{1}, j, s.cell, s.n_inside, s.n_stats, ...
                s.mean_abs_z, s.n_run, s.n_valid, s.interpretable);
        end
    end
    fclose(fid);
    fp = rk;
end

function D = decide(summ, outDir)
% Appendix A.9 decision rule (A-analogue decides; B supporting).
    need = {'D1','D2','PW','PI'};
    fid = fopen(fullfile(outDir,'T1_decision.csv'),'w');
    fprintf(fid,'item,value,note\n');
    ok = all(isfield(summ, need));
    if ok
        nA = cellfun(@(c) summ.(c).A.n, need);
        ok = all(nA >= 100);
    end
    if ~ok
        D = struct('verdict','not_decidable','reason', ...
            'D1, D2, PW and PI need at least 100 A-analogue replicates (pilot is not decisive).');
        fprintf(fid,'verdict,not_decidable,"%s"\n', D.reason);
        fclose(fid); return
    end
    d1 = summ.D1.A; d2 = summ.D2.A;
    pw = NaN; if isfield(summ.PW,'C'), pw = summ.PW.C.pW; end
    piR = summ.PI.A.pInvBest;
    storyB = (d1.pE > 0.30 && d1.reach) || (d2.pE > 0.30 && d2.reach);        % A.9c one-sided
    storyB2 = (d1.pE > 0.30 && d1.inside) || (d2.pE > 0.30 && d2.inside);     % A.9 two-sided
    storyA = d1.pE < 0.10 && d2.pE < 0.10 && pw >= 0.80 && piR >= 0.80;
    border = any([crosses(d1,0.10) crosses(d1,0.30) crosses(d2,0.10) crosses(d2,0.30)]);
    flagged = d1.invalid > 0.10 || d2.invalid > 0.10;
    v = verdictOf(storyB, storyA);
    v2 = verdictOf(storyB2, storyA);
    D = struct('verdict',v,'verdict_two_sided_check',v2,'borderline',border,'invalid_flag',flagged, ...
        'D1_freq',d1.pE,'D2_freq',d2.pE,'PW_recovery',pw,'PI_recovery',piR);
    fprintf(fid,'verdict,%s,"Appendix A.9 rule with the one-sided Delta-AICc check (A.9c)"\n', v);
    fprintf(fid,'verdict_two_sided_check,%s,"same rule with the original two-sided check (A.9), reported for transparency"\n', v2);
    fprintf(fid,'borderline,%d,"Wilson 95%% CI of a decision frequency crosses 10%% or 30%%: run 100 more replicates first"\n', border);
    fprintf(fid,'invalid_flag,%d,"more than 10%% invalid A-analogue replicates in D1 or D2"\n', flagged);
    fprintf(fid,'D1_freq_E_inv_A,%.4f,"CI %.4f-%.4f; observed Delta <= 97.5%% quantile: %d; inside 2.5-97.5%%: %d"\n', d1.pE, d1.lE, d1.hE, d1.reach, d1.inside);
    fprintf(fid,'D2_freq_E_inv_A,%.4f,"CI %.4f-%.4f; observed Delta <= 97.5%% quantile: %d; inside 2.5-97.5%%: %d"\n', d2.pE, d2.lE, d2.hE, d2.reach, d2.inside);
    fprintf(fid,'PW_recovery_C,%.4f,"E_weak in the C-analogue"\n', pw);
    fprintf(fid,'PI_recovery_A,%.4f,"M05 best and inverse in the A-analogue"\n', piR);
    fclose(fid);
end

function m = medianOmit(v)
    v = v(isfinite(v));
    if isempty(v), m = NaN; else, m = median(v); end
end

function v = verdictOf(storyB, storyA)
    if storyB, v = 'story_b';
    elseif storyA, v = 'story_a';
    else, v = 'mixed_b_with_a_secondary';
    end
end

function tf = crosses(s, thr)
    tf = s.lE < thr && s.hE > thr;
end

function [p, lo, hi] = wilson(x, n)
    if n == 0, p = NaN; lo = NaN; hi = NaN; return; end
    z = 1.959964; p = x/n;
    den = 1 + z^2/n;
    c = (p + z^2/(2*n))/den;
    h = z*sqrt(p*(1-p)/n + z^2/(4*n^2))/den;
    lo = max(0, c - h); hi = min(1, c + h);
end

function q = quantiles(v, ps)
    v = sort(v(:)); n = numel(v); q = zeros(size(ps));
    for j = 1:numel(ps)
        h = (n - 1)*ps(j) + 1; lo = floor(h); hi = min(lo + 1, n);
        q(j) = v(lo) + (h - lo)*(v(hi) - v(lo));
    end
end

% =========================================================================
% Timing, dry run, settings, data
% =========================================================================
function T = reportTiming(tim, o)
    secs = [tim.seconds];
    perRep = sum(secs);
    fprintf('\nT1 timing (one replicate of D1):\n');
    for k = 1:numel(tim)
        fprintf('  %s %s: %.1f s\n', tim(k).analysis, tim(k).model, tim(k).seconds);
    end
    tAB = sum(secs(ismember({tim.analysis},{'A','B'})));
    tC = sum(secs(strcmp({tim.analysis},'C')));
    pilot = 5*20*(tAB + tC);
    full = 4*(100*tAB + 50*tC);
    nc = o.cores_for_projection;
    fprintf('  per replicate: %.1f min (A+B %.1f, C %.1f)\n', perRep/60, tAB/60, tC/60);
    fprintf('  pilot (5 cells x 20): %.1f h serial, about %.1f h on %d workers\n', pilot/3600, pilot/3600/nc, nc);
    fprintf('  full (4 cells x 100/50): %.1f h serial, about %.1f h on %d workers\n', full/3600, full/3600/nc, nc);
    fprintf('  (the timing replicate is saved and reused by the pilot)\n\n');
    T = struct('per_rep_s',perRep,'pilot_h',pilot/3600,'full_h',full/3600);
end

function info = dryRun(cells, wells, sr, o, registry)
    info = struct('cell',{},'n_trans_A',{},'zero_end_A',{},'n_trans_B',{}, ...
        'n_wells_B',{},'mean_final',{},'pUp1',{},'pDown1',{});
    for c = 1:numel(cells)
        sp = cellSpec(cells{c}, sr, o);
        if strcmp(sp.latent,'diff') && o.test_mode, continue; end
        Y = simulateCell(sp, wells, o.seed + 100000*cellIndex(cells{c}) + 1, o, registry);
        [tA, tB, trajB, nRem] = buildAnalysisData(Y, wells, o.max_origin);
        fin = arrayfun(@(i) Y(numel(wells(i).t), i), 1:numel(wells));
        one = tA.x_from == 1;
        info(end+1) = struct('cell',cells{c},'n_trans_A',numel(tA.x_from), ...
            'zero_end_A',sum(tA.x_to == 0),'n_trans_B',numel(tB.x_from), ...
            'n_wells_B',numel(trajB),'mean_final',mean(fin), ...
            'pUp1',mean(tA.x_to(one) > 1),'pDown1',mean(tA.x_to(one) < 1)); %#ok<AGROW>
        fprintf('T1 dryrun %s: A %d transitions (%d end at 0), B %d transitions in %d wells, mean final count %.1f, P(up|1) %.3f, P(down|1) %.3f\n', ...
            cells{c}, info(end).n_trans_A, info(end).zero_end_A, info(end).n_trans_B, ...
            info(end).n_wells_B, info(end).mean_final, info(end).pUp1, info(end).pDown1);
        fprintf('            max simulated count %d; transitions removed as out of range (origin > %d): A %d, B %d\n', ...
            max(Y(:)), o.max_origin, nRem(1), nRem(2));
        if ~o.test_mode
            md = buildGroupedMomentData(trajB, struct('initial_conditions',[2 4 10]));
            fprintf('            C: %d grouped rows, %d eligible\n', height(md), sum(md.likelihood_eligible));
        end
    end
    fprintf('Real data for comparison: A 30447 transitions (43 end at 0), B 9890 in 114 wells, mean final count 128.7, P(up|1) 0.293, P(down|1) 0.042\n');
end

function sr = estimateSr(wells)
% Between-well spread of log growth rates (Appendix A.9, O4).
    lr = []; v = [];
    for i = 1:numel(wells)
        t = wells(i).t(:); y = wells(i).y(:);
        k = t >= 48 & y >= 5;
        if sum(k) < 5, continue; end
        X = [ones(sum(k),1) t(k)]; z = log(y(k));
        b = X \ z; res = z - X*b;
        s2 = sum(res.^2)/(sum(k) - 2);
        se = sqrt(s2 / sum((t(k) - mean(t(k))).^2));
        if b(2) <= 0, continue; end
        lr(end+1) = log(b(2)); v(end+1) = (se/b(2))^2; %#ok<AGROW>
    end
    % Robust version (Appendix A.9 amendment): one well with a constant count
    % has slope ~1e-17, so var(log r_i) is dominated by a single outlier.
    % Use the MAD-based SD of log r_i and the median relative SE^2.
    madSd = 1.4826*median(abs(lr - median(lr)));
    s2r = madSd^2 - median(v);
    sr = struct('s_r',sqrt(max(s2r,0)),'n_wells',numel(lr),'var_log_r',var(lr), ...
        'mad_sd_log_r',madSd,'mean_se2',mean(v),'median_se2',median(v), ...
        'median_r',exp(median(lr)),'s_r_naive',sqrt(max(var(lr) - mean(v),0)));
end

function writeSettings(path, o, sr)
    fid = fopen(path,'w');
    fprintf(fid,'setting,value\n');
    fprintf(fid,'stage,%s\n', o.stage);
    fprintf(fid,'seed_base,%d\n', o.seed);
    fprintf(fid,'replicate_seed,"seed_base + 100000*cell_index + rep (cells D1 D2 PW PI S1 S2 S3 = 1..7)"\n');
    fprintf(fid,'s_r,%.6f\n', sr.s_r);
    fprintf(fid,'s_r_n_wells,%d\n', sr.n_wells);
    fprintf(fid,'var_log_r,%.6f\n', sr.var_log_r);
    fprintf(fid,'mad_sd_log_r,%.6f\n', sr.mad_sd_log_r);
    fprintf(fid,'mean_relative_se2,%.6f\n', sr.mean_se2);
    fprintf(fid,'median_relative_se2,%.6f\n', sr.median_se2);
    fprintf(fid,'s_r_naive_formula,%.6f\n', sr.s_r_naive);
    fprintf(fid,'n3_net_rate,%.8g\n', o.n3_net_rate);
    fprintf(fid,'n3_lambda,%.8g\n', 0.0023706692 + o.n3_net_rate);
    fprintf(fid,'n3_mu,%.8g\n', 0.0023706692);
    fprintf(fid,'protocol_version,A.9c\n');
    fprintf(fid,'max_origin,%g\n', o.max_origin);
    fprintf(fid,'delta_check,"one-sided: observed Delta-AICc <= simulated 97.5%% quantile (A.9c); two-sided also reported"\n');
    fprintf(fid,'median_well_rate,%.6f\n', sr.median_r);
    fprintf(fid,'n_starts,%d\n', o.n_starts);
    fprintf(fid,'max_iterations,%d\n', o.max_iterations);
    fprintf(fid,'max_function_evaluations,%d\n', o.max_function_evaluations);
    fprintf(fid,'n_grouped_reps,%d\n', o.n_grouped_reps);
    fprintf(fid,'observed_delta_AICc_A,170.709403\n');
    fprintf(fid,'observed_delta_AICc_B,107.502095\n');
    fprintf(fid,'E_inv,"M05 lowest AICc of M01/M04/M05, valid, A < -a, a <= 1.01e-4"\n');
    fclose(fid);
end

function wells = readWells(csvPath)
    fid = fopen(csvPath,'r');
    assert(fid > 0, 'Cannot open %s', csvPath);
    fgetl(fid);
    C = textscan(fid,'%f %f %f %f %f %s %s %f %f %f %f %f %f %f %f %f', ...
        'Delimiter',',','EmptyValue',NaN);
    fclose(fid);
    id = C{1}; N0 = C{4}; t = C{8}; y = C{9};
    ids = unique(id);
    wells = repmat(struct('id',0,'N0',0,'t',[],'y',[]), numel(ids), 1);
    for k = 1:numel(ids)
        m = find(id == ids(k));
        [tk, ord] = sort(t(m)); m = m(ord);
        wells(k).id = ids(k); wells(k).N0 = N0(m(1));
        wells(k).t = tk(:); wells(k).y = y(m);
    end
end
