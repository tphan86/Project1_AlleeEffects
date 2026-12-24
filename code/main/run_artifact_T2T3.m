function results = run_artifact_T2T3(options)
%RUN_ARTIFACT_T2T3 Real-data mechanism tests T2 and T3 (Appendix A, Priority 1).
%
%   results = run_artifact_T2T3(struct('stage','dryrun'))
%   results = run_artifact_T2T3(struct('stage','run'))
%   results = run_artifact_T2T3(struct('stage','summarize'))
%
% QUESTIONS
%   T2  Low-count cutoff. Refit analyses A (357 wells) and B (114 wells,
%       N0 in {2,4,10}) using only transitions whose starting count is at
%       least k, k = 1, 2, 3, 4, 5, 8, 10. Conditioning on the starting
%       count keeps the Markov transition likelihood valid.
%       Readout: if the inverse signal (M05 best, inverse region) or the
%       Allee-vs-no-Allee Delta-AICc > 6 disappears by k = 3-5, the signal
%       lives in the 1-2 cell transitions.
%   T3  Zero policy on the same wells.
%         A and B: (i) exclude zero endpoints (current),
%                  (ii) floor all endpoints at 0.5 (zero origins included),
%                  (iii) drop the wells that ever read zero,
%                  (iv) treat each zero run as dropped frames and replace
%                       it by linear interpolation between the flanking
%                       positive counts (rounded, at least 1).
%         C:       (i) zeros included (current), (ii) zero wells dropped,
%                  (iii) zero runs interpolated as in (iv).
%       Readout: if B(iv) and C(iii) agree in the M05 region, the
%       B-versus-C contrast (inverse vs weak) was a zero-handling effect.
%
% MODELS  M01, M02, M04, M05, M09 (free gamma), as in Appendix A.
% LIKELIHOODS  order-2 Ait-Sahalia (A, B); grouped means/variances with
%   closure (C). Same bounds, validity guard and tolerances as T1.
%
% STAGES
%   dryrun     build every data set and print counts; no fitting
%   run        fit every (data set x model) job; resumable (one file per
%              fit in outputs/artifact/T2T3_fits/); parfor if available
%   summarize  write the CSV tables and the prespecified readouts
%
% OUTPUTS (Phase 2/outputs/artifact/)
%   T2T3_fits.csv              one row per fit
%   T2_cutoff_summary.csv      one row per analysis x cutoff
%   T3_zero_policy_summary.csv one row per analysis x zero policy
%   T2T3_readout.csv           the two prespecified readouts
%
% The baseline fits (T2 k = 1, T3 A(i) and B(i)) should reproduce the
% Phase 2 results (M05 inverse, a at its bound, Delta-AICc 170.7 for A and
% 107.5 for B); summarize prints this check.

    if nargin < 1 || isempty(options), options = struct(); end
    o = applyDefaults(options);
    here = fileparts(mfilename('fullpath'));
    phase2Root = fileparts(fileparts(here));
    for sub = {'models','simulation','likelihood','analysis','data_utils'}
        addpath(fullfile(phase2Root,'code',sub{1}));
    end
    outDir = fullfile(phase2Root,'outputs','artifact');
    fitDir = fullfile(outDir,'T2T3_fits');
    if ~exist(fitDir,'dir'), mkdir(fitDir); end

    wells = readWells(fullfile(phase2Root,'data','processed','bt474_clean.csv'));
    assert(numel(wells) == 357, 'Expected 357 wells.');
    datasets = buildDatasets(wells, o);
    fprintf('T2T3: %d data sets built.\n', numel(datasets));

    switch o.stage
        case 'dryrun'
            for d = datasets(:)'
                fprintf('  %-22s %-3s n_obs %6d  (%s)\n', d.key, d.analysis, d.n_obs, d.note);
            end
            results = struct('datasets',datasets);
            return
        case 'summarize'
            results = summarize(datasets, fitDir, outDir, o);
            return
        case 'run'
        otherwise
            error('run_artifact_T2T3:stage','Unknown stage %s.', o.stage);
    end

    reg = getModelRegistry('layer3','c');
    ids = {reg.model_id};
    models = o.models;
    jobs = {};
    for d = 1:numel(datasets)
        for m = 1:numel(models)
            f = fullfile(fitDir, sprintf('%s__%s.mat', datasets(d).key, models{m}));
            if exist(f,'file') && ~o.overwrite, continue; end
            jobs(end+1,:) = {d, models{m}, f}; %#ok<AGROW>
        end
    end
    fprintf('T2T3: %d fits to run (%d already on disk reused).\n', size(jobs,1), ...
        numel(datasets)*numel(models) - size(jobs,1));
    usePar = o.use_parfor && ~isempty(ver('parallel')) && license('test','Distrib_Computing_Toolbox');
    if usePar && isempty(gcp('nocreate')), parpool; end
    clk = tic;
    if usePar
        parfor j = 1:size(jobs,1)
            runJob(datasets(jobs{j,1}), reg(strcmp(ids, jobs{j,2})), jobs{j,2}, jobs{j,3}, o); %#ok<PFBNS>
        end
    else
        for j = 1:size(jobs,1)
            runJob(datasets(jobs{j,1}), reg(strcmp(ids, jobs{j,2})), jobs{j,2}, jobs{j,3}, o);
            fprintf('T2T3: %s %s done (%.1f min elapsed).\n', datasets(jobs{j,1}).key, ...
                jobs{j,2}, toc(clk)/60);
        end
    end
    fprintf('T2T3: run finished in %.1f min. Run stage ''summarize'' next.\n', toc(clk)/60);
    results = struct('n_jobs',size(jobs,1),'elapsed_min',toc(clk)/60);
end

% =========================================================================
function o = applyDefaults(o)
    d = struct('stage','dryrun','use_parfor',true,'overwrite',false, ...
        'models',{{'M01','M02','M04','M05','M09'}}, ...
        'cutoffs',[1 2 3 4 5 8 10], ...
        'n_starts',4,'max_iterations',600,'max_function_evaluations',6000, ...
        'grouped_max_iterations',200,'grouped_max_evaluations',2500, ...
        'ait_order',2,'state_floor',0.5,'max_trim_fraction',0.01, ...
        'max_standardized_drift',1,'validity_fraction',0.98,'penalty',1e100, ...
        'closure_step_hours',4,'seed',20261202);
    f = fieldnames(d);
    for k = 1:numel(f)
        if ~isfield(o,f{k}), o.(f{k}) = d.(f{k}); end
    end
end

% =========================================================================
% Data sets
% =========================================================================
function D = buildDatasets(wells, o)
    D = struct('key',{},'test',{},'analysis',{},'variant',{},'trans',{}, ...
        'traj',{},'zero_policy',{},'n_obs',{},'note',{});
    zeroWell = arrayfun(@(w) any(w.y == 0), wells);
    inB = arrayfun(@(w) ismember(w.N0, [2 4 10]), wells);
    interp = interpolateZeroRuns(wells);

    % T2: cutoffs (k = 1 is the baseline, shared with T3 (i))
    for an = {'A','B'}
        sel = true(numel(wells),1); if strcmp(an{1},'B'), sel = inB; end
        for k = o.cutoffs
            tr = transitions(wells(sel), {wells(sel).y}, false);
            keep = tr.x_from >= k;
            tr = subsetTrans(tr, keep);
            key = sprintf('T2_%s_k%02d', an{1}, k);
            D(end+1) = mk(key,'T2',an{1},sprintf('k=%d',k),tr,[],'exclude', ...
                sprintf('origins >= %d, zero endpoints excluded', k)); %#ok<AGROW>
        end
    end
    % T3: zero policies for transitions
    for an = {'A','B'}
        sel = true(numel(wells),1); if strcmp(an{1},'B'), sel = inB; end
        W = wells(sel);
        D(end+1) = mk(sprintf('T3_%s_i_exclude',an{1}),'T3',an{1},'i_exclude', ...
            transitions(W, {W.y}, false), [], 'exclude', 'positive origins, zero endpoints excluded'); %#ok<AGROW>
        D(end+1) = mk(sprintf('T3_%s_ii_floor',an{1}),'T3',an{1},'ii_floor', ...
            transitions(W, {W.y}, true), [], 'floor', 'all pairs incl. zero origins, endpoints floored at 0.5'); %#ok<AGROW>
        W3 = wells(sel & ~zeroWell);
        D(end+1) = mk(sprintf('T3_%s_iii_dropzero',an{1}),'T3',an{1},'iii_dropzero', ...
            transitions(W3, {W3.y}, false), [], 'exclude', sprintf('%d zero wells dropped', sum(sel & zeroWell))); %#ok<AGROW>
        D(end+1) = mk(sprintf('T3_%s_iv_interp',an{1}),'T3',an{1},'iv_interp', ...
            transitions(W, interp(sel), false), [], 'exclude', 'zero runs interpolated as dropped frames'); %#ok<AGROW>
    end
    % T3: grouped analysis C (always 114 wells; dropped wells are set to NaN)
    WB = wells(inB);
    yi = interp(inB); zB = zeroWell(inB);
    D(end+1) = mk('T3_C_i_include','T3','C','i_include',[],trajOf(WB,{WB.y}),'', ...
        'zeros included'); %#ok<AGROW>
    yd = {WB.y};
    for q = find(zB(:))', yd{q} = NaN(size(yd{q})); end
    D(end+1) = mk('T3_C_ii_dropzero','T3','C','ii_dropzero',[],trajOf(WB,yd),'', ...
        sprintf('%d zero wells dropped (set to NaN)', sum(zB))); %#ok<AGROW>
    D(end+1) = mk('T3_C_iii_interp','T3','C','iii_interp',[],trajOf(WB,yi),'', ...
        'zero runs interpolated'); %#ok<AGROW>
end

function d = mk(key, test, an, variant, tr, traj, zp, note)
    if ~isempty(tr), n = numel(tr.x_from); else, n = numel(traj); end
    d = struct('key',key,'test',test,'analysis',an,'variant',variant,'trans',tr, ...
        'traj',traj,'zero_policy',zp,'n_obs',n,'note',note);
end

function tr = transitions(W, Y, includeZeroOrigins)
    x0 = []; x1 = []; dt = [];
    for i = 1:numel(W)
        y = Y{i}(:); t = W(i).t(:);
        k = (1:numel(y)-1)';
        if ~includeZeroOrigins, k = k(y(k) > 0); end
        x0 = [x0; y(k)]; x1 = [x1; y(k+1)]; dt = [dt; t(k+1) - t(k)]; %#ok<AGROW>
    end
    tr = struct('x_from',x0,'x_to',x1,'dt_hours',dt);
end

function tr = subsetTrans(tr, keep)
    tr = struct('x_from',tr.x_from(keep),'x_to',tr.x_to(keep),'dt_hours',tr.dt_hours(keep));
end

function traj = trajOf(W, Y)
    traj = struct('N0',{},'time',{},'cellnum',{});
    for i = 1:numel(W)
        traj(end+1) = struct('N0',W(i).N0,'time',W(i).t(:),'cellnum',Y{i}(:)); %#ok<AGROW>
    end
end

function Y = interpolateZeroRuns(wells)
% Each run of zeros between two positive counts is replaced by linear
% interpolation between them (rounded, at least 1). A run reaching the end
% of the record would be left as zeros (none exist in BT-474).
    Y = cell(numel(wells),1);
    for i = 1:numel(wells)
        y = wells(i).y(:); t = wells(i).t(:);
        z = y == 0;
        if any(z)
            dz = diff([0; z; 0]); st = find(dz == 1); en = find(dz == -1) - 1;
            for k = 1:numel(st)
                if st(k) == 1 || en(k) == numel(y), continue; end
                a = st(k) - 1; b = en(k) + 1;
                f = (t(st(k):en(k)) - t(a)) / (t(b) - t(a));
                y(st(k):en(k)) = max(1, round(y(a) + f*(y(b) - y(a))));
            end
        end
        Y{i} = y;
    end
end

% =========================================================================
% Fitting
% =========================================================================
function runJob(d, model, modelId, file, o)
    if strcmp(d.analysis,'C')
        f = fitGrouped(model, d.traj, o, modelId);
    else
        f = fitTransition(model, d.trans, d.zero_policy, o, modelId);
    end
    f.key = d.key; f.test = d.test; f.analysis = d.analysis; f.variant = d.variant;
    f.n_data = d.n_obs;
    saveFit(file, f);
end

function saveFit(file, fit) %#ok<INUSD>
    save(file, 'fit');
end

function S = startPoints(modelId)
% Real-data A fit, real-data C fit, and two alternatives.
% Orders: M01 [r tau g]; M02 [r c tau g]; M04 [r a tau g];
% M05 [r A a tau g]; M09 [r c A a tau g].
    switch modelId
        case 'M01'
            S = [0.0100094 0.205348 0.654988; 0.0078493 0.062222 0.628815; ...
                 0.01 0.15 0.5; 0.01 0.30 0.9];
        case 'M02'
            S = [0.0100094 0 0.205348 0.654988; 0.0078492 0 0.062222 0.628815; ...
                 0.01 1e-4 0.2 0.6; 0.01 1e-5 0.1 0.55];
        case 'M04'
            S = [0.0100094 1e-6 0.205348 0.654988; 0.0086815 0.960321 0.066756 0.575814; ...
                 0.01 5 0.2 0.6; 0.01 30 0.1 0.55];
        case 'M05'
            S = [0.0086473 -4.62877 1e-6 0.208074 0.652283; ...
                 0.0109787 -23.2494 38.8811 0.0771052 0.513076; ...
                 0.0086 -4.63 1 0.2 0.65; 0.01 0 5 0.2 0.6];
        case 'M09'
            S = [0.0086473 0 -4.62877 1e-6 0.208074 0.652283; ...
                 0.0109787 0 -23.2494 38.8811 0.0771052 0.513076; ...
                 0.0086 1e-5 -4.63 1 0.2 0.65; 0.01 0 0 5 0.2 0.6];
    end
end

function f = fitTransition(model, trans, zp, o, modelId)
    S = startPoints(modelId); S = S(1:min(o.n_starts, size(S,1)), :);
    fo = struct('likelihood','aitsahalia','ait_order',o.ait_order, ...
        'n_starts',size(S,1),'start_points',S,'seed',o.seed, ...
        'use_fmincon',true,'fallback_on_error',true,'display','off', ...
        'max_iterations',o.max_iterations, ...
        'max_function_evaluations',o.max_function_evaluations, ...
        'optimality_tolerance',1e-8,'step_tolerance',1e-10, ...
        'function_tolerance',1e-8,'ordering_gap',1e-8,'penalty',o.penalty, ...
        'zero_policy',zp,'state_floor',o.state_floor, ...
        'max_trim_fraction',o.max_trim_fraction, ...
        'max_standardized_drift',o.max_standardized_drift);
    t0 = tic;
    try
        fit = fitOneModel(model, trans, fo);
        det = fit.likelihood_details;
        valid = fit.converged && fit.nll < o.penalty && ...
            det.max_standardized_drift < o.validity_fraction*o.max_standardized_drift && ...
            det.trim_fraction <= o.max_trim_fraction && isempty(det.failure_reason);
        f = packFit(modelId, fit.parameters, fit.nll, fit.AICc, fit.k, ...
            fit.n_transitions, fit.converged, valid, toc(t0), '');
    catch ME
        f = packFit(modelId, NaN(1,size(S,2)), Inf, Inf, size(S,2), ...
            numel(trans.x_from), false, false, toc(t0), ME.message);
    end
end

function f = fitGrouped(model, traj, o, modelId)
    S = startPoints(modelId); S = S([2 1 3 4], :); S = S(1:min(o.n_starts, size(S,1)), :);
    t0 = tic;
    try
        md = buildGroupedMomentData(traj, struct('initial_conditions',[2 4 10]));
        go = struct('weight_mean',1,'weight_variance',1,'penalty',o.penalty, ...
            'prediction_options',struct('method','closure','closure_step_hours',o.closure_step_hours));
        obj = @(th) safeGrouped(th, md, model, go, o.penalty);
        lb = double(model.lower_bounds(:).'); ub = double(model.upper_bounds(:).');
        useF = ~isempty(which('fmincon'));
        tro = struct('ordered_pairs',zeros(0,2),'ordering_gap',1e-8);
        best = Inf; bestTh = S(1,:); bestFlag = -99;
        for s = 1:size(S,1)
            th0 = min(max(S(s,:), lb), ub);
            try
                if useF
                    so = optimoptions('fmincon','Algorithm','sqp','Display','off', ...
                        'MaxIterations',o.grouped_max_iterations, ...
                        'MaxFunctionEvaluations',o.grouped_max_evaluations, ...
                        'OptimalityTolerance',1e-6,'StepTolerance',1e-9,'FunctionTolerance',1e-7);
                    [th, v, flag] = fmincon(obj, th0, [], [], [], [], lb, ub, [], so);
                else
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
        [nll, det] = negLogLikGroupedMoments(bestTh, md, model, go);
        k = model.number_of_parameters; n = det.n_components;
        AIC = 2*k + 2*nll;
        if n > k + 1, AICc = AIC + 2*k*(k+1)/(n - k - 1); else, AICc = Inf; end
        conv = bestFlag > 0 && nll < o.penalty;
        f = packFit(modelId, bestTh, nll, AICc, k, n, conv, conv && isfinite(nll), toc(t0), '');
    catch ME
        f = packFit(modelId, NaN(1,size(S,2)), Inf, Inf, size(S,2), NaN, false, false, toc(t0), ME.message);
    end
end

function v = safeGrouped(th, md, model, go, penalty)
    try
        v = negLogLikGroupedMoments(th, md, model, go);
        if ~isfinite(v) || ~isreal(v), v = penalty; end
    catch
        v = penalty;
    end
end

function f = packFit(modelId, th, nll, AICc, k, n, conv, valid, secs, err)
    p = struct('r',NaN,'c',NaN,'A',NaN,'a',NaN,'tau',NaN,'gamma',NaN);
    th = th(:)';
    names = struct('M01',{{'r','tau','gamma'}},'M02',{{'r','c','tau','gamma'}}, ...
        'M04',{{'r','a','tau','gamma'}},'M05',{{'r','A','a','tau','gamma'}}, ...
        'M09',{{'r','c','A','a','tau','gamma'}});
    nm = names.(modelId);
    if numel(th) == numel(nm)
        for q = 1:numel(nm), p.(nm{q}) = th(q); end
    end
    f = struct('key','','test','','analysis','','variant','','model',modelId, ...
        'r',p.r,'c',p.c,'A',p.A,'a',p.a,'tau',p.tau,'gamma',p.gamma, ...
        'nll',nll,'AICc',AICc,'k',k,'n_obs',n,'n_data',NaN,'converged',conv, ...
        'valid',valid,'seconds',secs,'error',err);
end

% =========================================================================
% Summaries and readouts
% =========================================================================
function region = swRegion(A, a)
    if ~isfinite(A) || ~isfinite(a), region = 'no_fit'; return; end
    if A > 1e-6, region = 'strong';
    elseif A + a > 1e-6, region = 'weak';
    elseif abs(A + a) <= 1e-6, region = 'none';
    else, region = 'inverse';
    end
end

function R = summarize(datasets, fitDir, outDir, o)
    F = [];
    for d = datasets(:)'
        for m = o.models
            file = fullfile(fitDir, sprintf('%s__%s.mat', d.key, m{1}));
            if ~exist(file,'file'), continue; end
            s = load(file, 'fit'); F = [F; s.fit]; %#ok<AGROW>
        end
    end
    assert(~isempty(F), 'No fits found in %s.', fitDir);
    fid = fopen(fullfile(outDir,'T2T3_fits.csv'),'w');
    fprintf(fid,'key,test,analysis,variant,model,valid,converged,nll,AICc,k,n_obs,r,c,A,a,tau,gamma,seconds,error\n');
    for f = F(:)'
        fprintf(fid,'%s,%s,%s,%s,%s,%d,%d,%.10g,%.10g,%d,%g,%.8g,%.8g,%.8g,%.8g,%.8g,%.8g,%.1f,"%s"\n', ...
            f.key, f.test, f.analysis, f.variant, f.model, f.valid, f.converged, f.nll, f.AICc, ...
            f.k, f.n_obs, f.r, f.c, f.A, f.a, f.tau, f.gamma, f.seconds, strrep(f.error,'"',''''));
    end
    fclose(fid);

    rows = struct('key',{},'test',{},'analysis',{},'variant',{},'n_obs',{},'best',{}, ...
        'region5',{},'a_bound5',{},'region9',{},'c9',{},'d15',{},'dNA',{},'signal',{}, ...
        'gamma5',{},'A5',{},'n_valid',{},'complete',{});
    for d = datasets(:)'
        G = F(strcmp({F.key}, d.key));
        if isempty(G), continue; end
        get = @(id) G(strcmp({G.model}, id));
        aic = inf(1,5); val = false(1,5);
        for q = 1:5
            g = get(o.models{q});
            if ~isempty(g), aic(q) = g.AICc; val(q) = g.valid; end
        end
        aicV = aic; aicV(~val) = Inf;
        [mn, ib] = min(aicV);
        if isfinite(mn), best = o.models{ib}; else, best = 'none_valid'; end
        m5 = get('M05'); m9 = get('M09');
        r5 = 'no_fit'; ab5 = false; g5 = NaN; A5 = NaN;
        if ~isempty(m5) && m5.valid
            r5 = swRegion(m5.A, m5.a); ab5 = m5.a <= 1e-6 + 1e-4; g5 = m5.gamma; A5 = m5.A;
        end
        r9 = 'no_fit'; c9 = NaN;
        if ~isempty(m9) && m9.valid, r9 = swRegion(m9.A, m9.a); c9 = m9.c; end
        d15 = aicV(1) - aicV(4);                           % M01 - M05
        dNA = min(aicV(1:2)) - min(aicV(3:5));             % best no-Allee - best Allee
        signal = strcmp(best,'M05') && strcmp(r5,'inverse') && dNA > 6;
        rows(end+1) = struct('key',d.key,'test',d.test,'analysis',d.analysis, ...
            'variant',d.variant,'n_obs',d.n_obs,'best',best,'region5',r5,'a_bound5',ab5, ...
            'region9',r9,'c9',c9,'d15',d15,'dNA',dNA,'signal',signal,'gamma5',g5,'A5',A5, ...
            'n_valid',sum(val),'complete',numel(G) == numel(o.models)); %#ok<AGROW>
    end
    hdr = 'test,analysis,variant,n_obs,n_valid_fits,complete,best_model,M05_region,M05_a_at_bound,M05_A,M05_gamma,M09_region,M09_c,dAICc_M01_minus_M05,dAICc_noAllee_minus_Allee,inverse_signal_present\n';
    for t = {'T2','T3'}
        name = 'T2_cutoff_summary.csv'; if strcmp(t{1},'T3'), name = 'T3_zero_policy_summary.csv'; end
        fid = fopen(fullfile(outDir,name),'w'); fprintf(fid, hdr);
        for r = rows(strcmp({rows.test}, t{1}))
            fprintf(fid,'%s,%s,%s,%d,%d,%d,%s,%s,%d,%.5g,%.5g,%s,%.4g,%.4g,%.4g,%d\n', r.test, ...
                r.analysis, r.variant, r.n_obs, r.n_valid, r.complete, r.best, r.region5, ...
                r.a_bound5, r.A5, r.gamma5, r.region9, r.c9, r.d15, r.dNA, r.signal);
        end
        fclose(fid);
    end
    R = struct('rows',rows,'readout',readouts(rows, outDir));
end

function out = readouts(rows, outDir)
    fid = fopen(fullfile(outDir,'T2T3_readout.csv'),'w');
    fprintf(fid,'item,value,note\n');
    out = struct();
    % baseline check against Phase 2
    for an = {'A','B'}
        b = rows(strcmp({rows.key}, sprintf('T2_%s_k01', an{1})));
        if ~isempty(b)
            fprintf(fid,'baseline_%s,"%s / %s / dAICc(M01-M05) %.2f","Phase 2: M05 inverse, a at bound, dAICc %s"\n', ...
                an{1}, b.best, b.region5, b.d15, conditional(strcmp(an{1},'A'),'170.71','107.50'));
        end
    end
    % T2 readout
    for an = {'A','B'}
        R2 = rows(strcmp({rows.test},'T2') & strcmp({rows.analysis}, an{1}));
        if isempty(R2), continue; end
        ks = cellfun(@(v) sscanf(v,'k=%d'), {R2.variant});
        [ks, ord] = sort(ks); R2 = R2(ord);
        gone = find(~[R2.signal], 1);
        if isempty(gone), kGone = NaN; else, kGone = ks(gone); end
        byFive = isfinite(kGone) && kGone <= 5;
        out.(['T2_' an{1}]) = kGone;
        fprintf(fid,'T2_%s_first_k_without_signal,%g,"signal = M05 best, inverse region, best Allee beats best no-Allee by > 6 AICc"\n', an{1}, kGone);
        fprintf(fid,'T2_%s_disappears_by_k5,%d,"prespecified readout: 1 means the inverse signal depends on the lowest-count transitions (gone by k <= 5)"\n', an{1}, byFive);
    end
    % T3 readout
    g = @(k) rows(strcmp({rows.key}, k));
    bi = g('T3_B_i_exclude'); ci = g('T3_C_i_include');
    biv = g('T3_B_iv_interp'); ciii = g('T3_C_iii_interp');
    if ~isempty(bi) && ~isempty(ci)
        fprintf(fid,'T3_baseline_B_vs_C,"%s vs %s","current zero policies (Phase 2 contrast: inverse vs weak)"\n', bi.region5, ci.region5);
    end
    if ~isempty(biv) && ~isempty(ciii)
        agree = strcmp(biv.region5, ciii.region5);
        out.T3_agree = agree;
        fprintf(fid,'T3_B_iv_vs_C_iii,"%s vs %s","zero runs interpolated in both"\n', biv.region5, ciii.region5);
        fprintf(fid,'T3_regions_agree_after_interpolation,%d,"prespecified readout: 1 means the B-versus-C contrast was a zero-handling effect"\n', agree);
    end
    for an = {'A','B','C'}
        R3 = rows(strcmp({rows.test},'T3') & strcmp({rows.analysis}, an{1}));
        for r = R3
            fprintf(fid,'T3_%s_%s,"%s / %s","best model / M05 region"\n', an{1}, r.variant, r.best, r.region5);
        end
    end
    fclose(fid);
end

function s = conditional(c, a, b)
    if c, s = a; else, s = b; end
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
