function results = run_T9_pit(options)
%RUN_T9_PIT Goodness of fit by probability integral transform (Appendix A, T9).
%
%   results = run_T9_pit()                       % analyses A and B
%   results = run_T9_pit(struct('analyses',{{'A'}}))
%
% WHAT IT DOES
%   For every observed transition x_from -> x_to (positive origin), the fitted
%   order-2 Ait-Sahalia transition distribution of M01 and of M05 is turned
%   into a cumulative distribution F, and the observed count is mapped to
%       u = F(x_to - 1/2) + V*(F(x_to + 1/2) - F(x_to - 1/2)),  V ~ U(0,1),
%   the randomized PIT for integer data (Czado, Gneiting & Held 2009). A zero
%   count is scored on [0, 1/2]: u = V*F(1/2). If the model is right, u is
%   uniform on (0,1) in every origin bin. Too many u near 0 or 1 means the
%   model puts too little probability where the counts actually land.
%
% CDF OF THE EXPANSION
%   With z = (g(x) - g(x_from))/sqrt(dt), g the Lamperti map, and the signed
%   Hermite terms H_n = (-1)^n He_n used in negLogLikAitSahalia,
%       F(z) = Phi(z) + phi(z)*(eta1 - eta2*z + eta3*(z^2-1) - eta4*(z^3-3z)),
%   from int_{-inf}^z phi(s) He_n(s) ds = -phi(z) He_{n-1}(z). F is clipped
%   to [0,1] and forced to be monotone in the count.
%
% FITS USED (no refitting)
%   outputs/artifact/T2T3_fits/T2_<A|B>_k01__M01.mat and __M05.mat, the
%   baseline fits (identical to the Phase 2 fits). M01 is evaluated as M05
%   with A = -a, which is the same drift r*x exactly. The script recomputes
%   the log-likelihood of each fit and stops if it differs from the saved
%   value by more than 1e-3 (a check that the closed-form derivatives below
%   match the Symbolic-Toolbox derivatives used in fitting).
%
% OUTPUTS
%   outputs/artifact/T9_pit_summary.csv   one row per analysis x model x bin
%   outputs/artifact/T9_pit_values.csv    one row per transition
%   outputs/artifact/T9_settings.csv
%   figures/artifact/T9_pit_<A|B>.png     PIT histograms by origin bin
%
% P-values (KS, chi-square on 10 bins) treat transitions as independent;
% transitions within a well are not, so read them as descriptive.
% Runs in MATLAB or Octave; no toolbox needed. Runtime: under a minute.

    if nargin < 1 || isempty(options), options = struct(); end
    o = struct('analyses',{{'A','B'}},'seed',20261203, ...
        'bin_edges',[1 2 3 6 21 101 Inf],'bin_labels',{{'1','2','3-5','6-20','21-100','>100'}}, ...
        'nll_tolerance',1e-3);
    f = fieldnames(options);
    for q = 1:numel(f), o.(f{q}) = options.(f{q}); end

    here = fileparts(mfilename('fullpath'));
    phase2Root = fileparts(fileparts(here));
    outDir = fullfile(phase2Root,'outputs','artifact');
    fitDir = fullfile(outDir,'T2T3_fits');
    figDir = fullfile(phase2Root,'figures','artifact');
    if ~exist(figDir,'dir'), mkdir(figDir); end
    wells = readWells(fullfile(phase2Root,'data','processed','bt474_clean.csv'));
    assert(numel(wells) == 357, 'Expected 357 wells.');

    rand('twister', o.seed); %#ok<RAND>  % same stream in MATLAB and Octave
    S = {}; Vals = {}; Set = {};
    for an = o.analyses
        an = an{1};
        sel = true(numel(wells),1);
        if strcmp(an,'B'), sel = arrayfun(@(w) ismember(w.N0,[2 4 10]), wells); end
        tr = transitions(wells(sel));
        V = rand(numel(tr.x_from),1);          % one V per transition, shared by both models
        U = zeros(numel(tr.x_from),2); LD = NaN(numel(tr.x_from),2);
        mods = {'M01','M05'};
        for m = 1:2
            s = load(fullfile(fitDir, sprintf('T2_%s_k01__%s.mat', an, mods{m})), 'fit');
            fit = s.fit;
            th = thetaOf(fit, mods{m});
            [U(:,m), LD(:,m), nllPos, maxSD] = pit(tr, th, V);
            dNll = nllPos - fit.nll;
            fprintf('T9 %s %s: recomputed nll %.4f, saved %.4f (diff %.2e); max standardized drift %.3f\n', ...
                an, mods{m}, nllPos, fit.nll, dNll, maxSD);
            assert(abs(dNll) < o.nll_tolerance, ...
                'Recomputed log-likelihood does not match the saved fit (%s %s).', an, mods{m});
            Set(end+1,:) = {an, mods{m}, fit.r, th(2), th(3), fit.tau, fit.gamma, fit.nll, nllPos, maxSD}; %#ok<AGROW>
        end
        bin = discretize_(tr.x_from, o.bin_edges);
        for m = 1:2
            for b = 1:numel(o.bin_labels)
                k = bin == b;
                u = U(k,m);
                [D, pKS] = ksUniform(u);
                [~, pChi] = chiUniform(u, 10);
                evid = sum(LD(k & tr.x_to > 0,2) - LD(k & tr.x_to > 0,1));
                S(end+1,:) = {an, mods{m}, o.bin_labels{b}, nnz(k), nnz(k & tr.x_to == 0), ...
                    mean(u), var(u), mean(u < 0.05), mean(u > 0.95), mean(u < 0.10), mean(u > 0.90), ...
                    mean(u < 0.001), mean(u > 0.999), ...
                    D, pKS, pChi, evid}; %#ok<AGROW>
            end
        end
        Vals{end+1} = [repmat({an},numel(tr.x_from),1), num2cell([tr.well, tr.x_from, tr.x_to, tr.dt_hours, bin, U, LD])]; %#ok<AGROW>
        plotPit(U, bin, o.bin_labels, an, fullfile(figDir, sprintf('T9_pit_%s.png', an)));
    end

    writeCell(fullfile(outDir,'T9_pit_summary.csv'), ...
        {'analysis','model','origin_bin','n','n_zero_endpoint','mean_u','var_u', ...
         'share_u_lt_0.05','share_u_gt_0.95','share_u_lt_0.10','share_u_gt_0.90', ...
         'share_u_lt_0.001','share_u_gt_0.999', ...
         'ks_D','ks_p','chi2_p_10bins','loglik_M05_minus_M01_in_bin'}, S);
    writeCell(fullfile(outDir,'T9_settings.csv'), ...
        {'analysis','model','r','A_used','a_used','tau','gamma','nll_saved','nll_recomputed','max_standardized_drift'}, Set);
    V = vertcat(Vals{:});
    writeCell(fullfile(outDir,'T9_pit_values.csv'), ...
        {'analysis','well','x_from','x_to','dt_hours','origin_bin','u_M01','u_M05','logdens_M01','logdens_M05'}, V);
    fprintf('T9: wrote T9_pit_summary.csv, T9_pit_values.csv, T9_settings.csv and figures.\n');
    fprintf('Uniform reference: mean 0.5, variance 0.0833, 5%% beyond 0.05/0.95, 0.1%% beyond 0.001/0.999.\n');
    results = struct('summary',{S},'settings',{Set});
end

% =========================================================================
function th = thetaOf(fit, modelId)
% th = [r A a tau gamma]; M01 is M05 with A = -a (drift r*x exactly).
    if strcmp(modelId,'M01')
        th = [fit.r, -1, 1, fit.tau, fit.gamma];
    else
        th = [fit.r, fit.A, fit.a, fit.tau, fit.gamma];
    end
end

function [u, logDens, nllPos, maxSD] = pit(tr, th, V)
    x0 = tr.x_from; x1 = tr.x_to; dt = tr.dt_hours;
    r = th(1); A = th(2); a = th(3); tau = th(4); g = th(5);
    [m0, m1, m2, m3] = muDerivs(x0, r, A, a, tau, g);
    maxSD = max(abs(m0).*sqrt(dt));
    eta1 = -m0.*sqrt(dt) - 0.25.*(2.*m0.*m1 + m2).*dt.^(3/2);
    eta2 = 0.5.*(m0.^2 + m1).*dt + (6.*m0.^2.*m1 + 4.*m1.^2 + 7.*m0.*m2 + 2.*m3).*dt.^2./12;
    eta3 = -(m0.^3 + 3.*m0.*m1 + m2).*dt.^(3/2)./6;
    eta4 = (m0.^4 + 6.*m0.^2.*m1 + 3.*m1.^2 + 4.*m0.*m2 + m3).*dt.^2./24;
    E = [eta1 eta2 eta3 eta4];

    % log density at positive endpoints (same formula as negLogLikAitSahalia)
    pos = x1 > 0;
    z = lampDelta(x0(pos), x1(pos), tau, g)./sqrt(dt(pos));
    Ep = E(pos,:);
    corr = 1 + Ep(:,1).*(-z) + Ep(:,2).*(z.^2-1) + Ep(:,3).*(3*z - z.^3) + Ep(:,4).*(z.^4 - 6*z.^2 + 3);
    corr(~isfinite(corr) | corr <= 1e-12) = 1e-12;
    logDens = NaN(size(x0));
    logDens(pos) = -0.5*(log(2*pi) + z.^2) - 0.5*log(dt(pos)) + log(corr) - log(tau.*x1(pos).^g);
    nllPos = -sum(logDens(pos));

    % CDF at the cell edges
    lo = cdfX(max(x1 - 0.5, 0.5), x0, dt, E, tau, g);
    hi = cdfX(x1 + 0.5, x0, dt, E, tau, g);
    lo(x1 == 0) = 0;
    hi(x1 == 0) = cdfX(0.5*ones(nnz(x1==0),1), x0(x1==0), dt(x1==0), E(x1==0,:), tau, g);
    hi = max(hi, lo);
    u = lo + V.*(hi - lo);
end

function F = cdfX(x, x0, dt, E, tau, g)
    z = lampDelta(x0, x, tau, g)./sqrt(dt);
    phi = exp(-0.5*z.^2)/sqrt(2*pi);
    Phi = 0.5*erfc(-z/sqrt(2));
    F = Phi + phi.*(E(:,1) - E(:,2).*z + E(:,3).*(z.^2 - 1) - E(:,4).*(z.^3 - 3*z));
    F = min(max(F, 0), 1);
end

function d = lampDelta(x0, x1, tau, g)
% g(x1) - g(x0) for the Lamperti map g(x) = x^(1-gamma)/(tau(1-gamma)).
    if abs(g - 1) < 1e-12
        d = (log(x1) - log(x0))./tau;
    else
        q = 1 - g;
        d = exp(q.*log(x0)).*expm1(q.*(log(x1) - log(x0)))./(tau.*q);
    end
end

function [m0, m1, m2, m3] = muDerivs(x, r, A, a, tau, g)
% Transformed drift mu_Y of b(x) = r*x*(x-A)/(x+a), sigma = tau*x^g, and
% mu_k = sigma * d mu_{k-1}/dx (generated with SymPy, same definitions as
% negLogLikAitSahalia.m).
    m0 = -g.*tau.*x.^g./(2*x) + r.*x.*x.^(-g).*(-A + x)./(tau.*(a + x));
    m1 = x.^(-g - 2).*(g.*tau.^2.*x.^(3*g).*(1 - g).*(a + x).^2/2 - r.*x.^(g + 2).*(a + x).*(A - g.*(A - x) - 2*x) + r.*x.^(g + 3).*(A - x))./(a + x).^2;
    m2 = tau.*x.^g.*(x.^(-g - 2).*(3*g.^2.*tau.^2.*x.^(3*g).*(1 - g).*(a + x).^2./(2*x) + g.*tau.^2.*x.^(3*g).*(1 - g).*(2*a + 2*x)/2 - r.*x.^(g + 2).*(a + x).*(g - 2) - r.*x.^(g + 2).*(A - g.*(A - x) - 2*x) - r.*x.^(g + 3) - r.*x.^(g + 2).*(a + x).*(g + 2).*(A - g.*(A - x) - 2*x)./x + r.*x.^(g + 3).*(A - x).*(g + 3)./x)./(a + x).^2 - 2*x.^(-g - 2).*(g.*tau.^2.*x.^(3*g).*(1 - g).*(a + x).^2/2 - r.*x.^(g + 2).*(a + x).*(A - g.*(A - x) - 2*x) + r.*x.^(g + 3).*(A - x))./(a + x).^3 + x.^(-g - 2).*(-g - 2).*(g.*tau.^2.*x.^(3*g).*(1 - g).*(a + x).^2/2 - r.*x.^(g + 2).*(a + x).*(A - g.*(A - x) - 2*x) + r.*x.^(g + 3).*(A - x))./(x.*(a + x).^2));
    m3 = tau.*x.^g.*(g.*tau.*x.^g.*(x.^(-g - 2).*(3*g.^2.*tau.^2.*x.^(3*g).*(1 - g).*(a + x).^2./(2*x) + g.*tau.^2.*x.^(3*g).*(1 - g).*(2*a + 2*x)/2 - r.*x.^(g + 2).*(a + x).*(g - 2) - r.*x.^(g + 2).*(A - g.*(A - x) - 2*x) - r.*x.^(g + 3) - r.*x.^(g + 2).*(a + x).*(g + 2).*(A - g.*(A - x) - 2*x)./x + r.*x.^(g + 3).*(A - x).*(g + 3)./x)./(a + x).^2 - 2*x.^(-g - 2).*(g.*tau.^2.*x.^(3*g).*(1 - g).*(a + x).^2/2 - r.*x.^(g + 2).*(a + x).*(A - g.*(A - x) - 2*x) + r.*x.^(g + 3).*(A - x))./(a + x).^3 + x.^(-g - 2).*(-g - 2).*(g.*tau.^2.*x.^(3*g).*(1 - g).*(a + x).^2/2 - r.*x.^(g + 2).*(a + x).*(A - g.*(A - x) - 2*x) + r.*x.^(g + 3).*(A - x))./(x.*(a + x).^2))./x + tau.*x.^g.*(x.^(-g - 2).*(9*g.^3.*tau.^2.*x.^(3*g).*(1 - g).*(a + x).^2./(2*x.^2) + 3*g.^2.*tau.^2.*x.^(3*g).*(1 - g).*(2*a + 2*x)./x - 3*g.^2.*tau.^2.*x.^(3*g).*(1 - g).*(a + x).^2./(2*x.^2) + g.*tau.^2.*x.^(3*g).*(1 - g) - 2*r.*x.^(g + 2).*(g - 2) - 2*r.*x.^(g + 2).*(a + x).*(g - 2).*(g + 2)./x - 2*r.*x.^(g + 2).*(g + 2).*(A - g.*(A - x) - 2*x)./x - 2*r.*x.^(g + 3).*(g + 3)./x - r.*x.^(g + 2).*(a + x).*(g + 2).^2.*(A - g.*(A - x) - 2*x)./x.^2 + r.*x.^(g + 2).*(a + x).*(g + 2).*(A - g.*(A - x) - 2*x)./x.^2 + r.*x.^(g + 3).*(A - x).*(g + 3).^2./x.^2 - r.*x.^(g + 3).*(A - x).*(g + 3)./x.^2)./(a + x).^2 - 4*x.^(-g - 2).*(3*g.^2.*tau.^2.*x.^(3*g).*(1 - g).*(a + x).^2./(2*x) + g.*tau.^2.*x.^(3*g).*(1 - g).*(2*a + 2*x)/2 - r.*x.^(g + 2).*(a + x).*(g - 2) - r.*x.^(g + 2).*(A - g.*(A - x) - 2*x) - r.*x.^(g + 3) - r.*x.^(g + 2).*(a + x).*(g + 2).*(A - g.*(A - x) - 2*x)./x + r.*x.^(g + 3).*(A - x).*(g + 3)./x)./(a + x).^3 + 6*x.^(-g - 2).*(g.*tau.^2.*x.^(3*g).*(1 - g).*(a + x).^2/2 - r.*x.^(g + 2).*(a + x).*(A - g.*(A - x) - 2*x) + r.*x.^(g + 3).*(A - x))./(a + x).^4 + 2*x.^(-g - 2).*(-g - 2).*(3*g.^2.*tau.^2.*x.^(3*g).*(1 - g).*(a + x).^2./(2*x) + g.*tau.^2.*x.^(3*g).*(1 - g).*(2*a + 2*x)/2 - r.*x.^(g + 2).*(a + x).*(g - 2) - r.*x.^(g + 2).*(A - g.*(A - x) - 2*x) - r.*x.^(g + 3) - r.*x.^(g + 2).*(a + x).*(g + 2).*(A - g.*(A - x) - 2*x)./x + r.*x.^(g + 3).*(A - x).*(g + 3)./x)./(x.*(a + x).^2) - 4*x.^(-g - 2).*(-g - 2).*(g.*tau.^2.*x.^(3*g).*(1 - g).*(a + x).^2/2 - r.*x.^(g + 2).*(a + x).*(A - g.*(A - x) - 2*x) + r.*x.^(g + 3).*(A - x))./(x.*(a + x).^3) + x.^(-g - 2).*(-g - 2).^2.*(g.*tau.^2.*x.^(3*g).*(1 - g).*(a + x).^2/2 - r.*x.^(g + 2).*(a + x).*(A - g.*(A - x) - 2*x) + r.*x.^(g + 3).*(A - x))./(x.^2.*(a + x).^2) - x.^(-g - 2).*(-g - 2).*(g.*tau.^2.*x.^(3*g).*(1 - g).*(a + x).^2/2 - r.*x.^(g + 2).*(a + x).*(A - g.*(A - x) - 2*x) + r.*x.^(g + 3).*(A - x))./(x.^2.*(a + x).^2)));
end

function b = discretize_(x, edges)
    b = zeros(size(x));
    for k = 1:numel(edges)-1
        b(x >= edges(k) & x < edges(k+1)) = k;
    end
end

function [D, p] = ksUniform(u)
    n = numel(u);
    if n == 0, D = NaN; p = NaN; return; end
    us = sort(u(:));
    D = max(max((1:n)'/n - us), max(us - (0:n-1)'/n));
    lam = (sqrt(n) + 0.12 + 0.11/sqrt(n))*D;
    j = (1:100)';
    p = min(max(2*sum((-1).^(j-1).*exp(-2*j.^2*lam^2)), 0), 1);
end

function [X2, p] = chiUniform(u, nb)
    n = numel(u);
    if n < 5*nb, X2 = NaN; p = NaN; return; end
    c = histc(min(floor(u*nb), nb-1), 0:nb-1);
    e = n/nb;
    X2 = sum((c(:) - e).^2/e);
    p = 1 - gammainc(X2/2, (nb-1)/2);
end

function plotPit(U, bin, labels, an, file)
    fh = figure('Visible','off','Position',[100 100 1400 520]);
    mods = {'M01 (no Allee)','M05 (signed Allee)'};
    for m = 1:2
        for b = 1:numel(labels)
            subplot(2, numel(labels), (m-1)*numel(labels) + b);
            u = U(bin == b, m);
            c = histc(min(floor(u*10), 9), 0:9);
            bar(0.05:0.1:0.95, c(:)/max(numel(u),1)*10, 1, 'FaceColor',[0.55 0.65 0.8], 'EdgeColor','w');
            hold on; plot([0 1],[1 1],'k--'); hold off;
            xlim([0 1]); ylim([0 3]);
            title(sprintf('%s, x_{from} %s (n=%d)', an, labels{b}, numel(u)), 'FontSize', 8);
            if b == 1, ylabel(mods{m}); end
            if m == 2, xlabel('PIT u'); end
        end
    end
    print(fh, file, '-dpng', '-r150');
    close(fh);
end

function tr = transitions(W)
    x0 = []; x1 = []; dt = []; wid = [];
    for i = 1:numel(W)
        y = W(i).y(:); t = W(i).t(:);
        k = (1:numel(y)-1)';
        k = k(y(k) > 0 & isfinite(y(k)) & isfinite(y(k+1)));
        x0 = [x0; y(k)]; x1 = [x1; y(k+1)]; dt = [dt; t(k+1) - t(k)]; %#ok<AGROW>
        wid = [wid; repmat(W(i).id, numel(k), 1)]; %#ok<AGROW>
    end
    tr = struct('x_from',x0,'x_to',x1,'dt_hours',dt,'well',wid);
end

function writeCell(file, header, C)
    fid = fopen(file,'w');
    fprintf(fid, '%s\n', strjoin(header, ','));
    for i = 1:size(C,1)
        parts = cell(1, size(C,2));
        for j = 1:size(C,2)
            v = C{i,j};
            if ischar(v), parts{j} = v; else, parts{j} = sprintf('%.6g', v); end
        end
        fprintf(fid, '%s\n', strjoin(parts, ','));
    end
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
