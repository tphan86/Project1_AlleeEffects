function results = run_simulators()
%RUN_SIMULATORS Verify and illustrate the Phase 2 scalar SDE simulators.
%
%   results = run_simulators()
%
%   This self-contained driver exercises the Phase 2 one-dimensional SDE
%   simulation framework on four representative examples:
%
%       1. geometric Brownian motion (GBM);
%       2. stochastic logistic growth;
%       3. logistic growth with a strong Allee threshold;
%       4. square-root noise with several zero-boundary treatments.
%
%   The purpose of the file is not to fit data. Instead, it checks that the
%   simulation routines behave as expected, illustrates qualitative model
%   behavior, creates publication-ready figures, and returns numerical
%   summaries that can be used in the project documentation.
%
% -------------------------------------------------------------------------
% WHAT THE DRIVER VERIFIES
% -------------------------------------------------------------------------
%
%   GBM example
%       * compares Euler--Maruyama, Milstein, and Ozaki sample paths;
%       * compares their Monte Carlo means with the exact GBM mean;
%       * estimates the empirical strong-convergence orders of
%         Euler--Maruyama and Milstein.
%
%   Logistic example
%       * simulates model M02 with gamma=1;
%       * compares the final Monte Carlo means from the three solvers;
%       * shows the derived carrying scale K=r/c.
%
%   Strong-Allee example
%       * simulates model M07 from an initial value below the threshold A;
%       * simulates the same model from an initial value above A;
%       * displays 10th--90th percentile bands and median trajectories.
%
%   Square-root-noise example
%       * simulates model M01 with gamma=1/2;
%       * compares absorb, truncate, and reflect boundary treatments;
%       * reports the fraction of paths exactly equal to zero at the final
%         time;
%       * confirms that zero is attainable for gamma=1/2 but not for gamma=1.
%
% -------------------------------------------------------------------------
% INPUTS
% -------------------------------------------------------------------------
%
%   This function has no input arguments.
%
%   All model parameters, time grids, sample sizes, random seeds, and figure
%   settings are specified inside the local example functions.
%
% -------------------------------------------------------------------------
% OUTPUT
% -------------------------------------------------------------------------
%
%   results
%       Structure with four top-level fields:
%
%       results.gbm
%           Structure returned by gbmExamples. It contains:
%
%               em_order
%                   Estimated Euler--Maruyama strong-convergence order.
%
%               milstein_order
%                   Estimated Milstein strong-convergence order.
%
%               step_sizes
%                   Vector of time-step sizes used in the convergence test.
%
%               em_errors
%                   Mean absolute terminal strong errors for EM.
%
%               milstein_errors
%                   Mean absolute terminal strong errors for Milstein.
%
%       results.logistic
%           Structure returned by logisticExample. It contains:
%
%               theta
%                   Parameter vector [r,c,tau].
%
%               derived_K
%                   Carrying scale K=r/c.
%
%               final_means
%                   Final-time Monte Carlo means for
%                   [EM, Milstein, Ozaki].
%
%       results.strong_allee
%           Structure returned by strongAlleeExample. It contains:
%
%               theta
%                   Parameter vector [r,c,A,tau].
%
%               derived_K
%                   Carrying scale K=r/c.
%
%               A
%                   Strong-Allee threshold.
%
%               final_means
%                   Final-time means for starts below and above A.
%
%       results.square_root
%           Structure returned by squareRootExample. It contains:
%
%               theta
%                   Parameter vector [r,tau].
%
%               absorption_fractions
%                   3-by-3 matrix of final exact-zero fractions.
%
%               absorption_fraction_table
%                   Labeled MATLAB table of the same fractions.
%
%               gamma_half_attainable
%                   Boundary-classification result for gamma=1/2.
%
%               gamma_one_attainable
%                   Boundary-classification result for gamma=1.
%
% -------------------------------------------------------------------------
% GENERATED FIGURES
% -------------------------------------------------------------------------
%
%   Figures are written to
%
%       <phase2Root>/figures/simulation/
%
%   in both PNG and vector PDF form:
%
%       gbm_paths_and_moments.png/.pdf
%       gbm_strong_convergence.png/.pdf
%       logistic_method_comparison.png/.pdf
%       strong_allee_threshold.png/.pdf
%       square_root_boundary_treatments.png/.pdf
%
%   The figures are created with Visible='off', so the driver can run in a
%   noninteractive or batch environment without opening figure windows.
%
% -------------------------------------------------------------------------
% PROJECT-FOLDER ASSUMPTION
% -------------------------------------------------------------------------
%
%   The file is expected to live three directory levels below phase2Root.
%   The code determines phase2Root from the full path of this file:
%
%       thisFile = mfilename('fullpath');
%       phase2Root = fileparts(fileparts(fileparts(thisFile)));
%
%   It then adds only these folders to the MATLAB path:
%
%       code/models
%       code/analysis
%       code/simulation
%
%   This avoids adding the entire project tree and reduces the chance of
%   accidentally calling obsolete or duplicate functions.
%
% -------------------------------------------------------------------------
% REQUIRED PROJECT FUNCTIONS
% -------------------------------------------------------------------------
%
%   The following functions must be available in the added project folders:
%
%       simulateSDE
%       getModelRegistry
%       boundaryClassification
%
%   The selected simulators in turn require:
%
%       eulerMaruyama1D
%       milstein1D
%       ozaki1D
%       applyBoundaryTreatment
%
% -------------------------------------------------------------------------
% REPRODUCIBILITY
% -------------------------------------------------------------------------
%
%   Each experiment sets a fixed random seed before generating Brownian
%   increments. In examples comparing numerical methods pathwise, the same
%   increment matrix is supplied to every method. This ensures that observed
%   differences come from the numerical schemes rather than from different
%   Brownian realizations.
%
% -------------------------------------------------------------------------
% BASIC USE
% -------------------------------------------------------------------------
%
%       results = run_simulators();
%
%       results.gbm.em_order
%       results.gbm.milstein_order
%       results.logistic.final_means
%       results.square_root.absorption_fraction_table
%
% -------------------------------------------------------------------------
% IMPORTANT INTERPRETATION NOTES
% -------------------------------------------------------------------------
%
%   1. The Monte Carlo sample sizes and time steps are selected for
%      verification and illustration. They are not automatically sufficient
%      for final scientific conclusions.
%
%   2. Boundary treatments define different numerical processes. In
%      particular, truncation and reflection do not represent permanent
%      extinction in the same way as absorb_zero.
%
%   3. The empirical convergence-order calculation is a numerical diagnostic.
%      Its estimate depends on the tested step sizes, number of paths, and
%      random realization.
%
%   4. The Ozaki implementation used by this project is an Ozaki-style local
%      linearization with frozen diffusion. It should not be confused with a
%      full Lamperti-based Shoji--Ozaki transition unless the underlying
%      solver has been replaced accordingly.
%
% See also SIMULATESDE, GETMODELREGISTRY, BOUNDARYCLASSIFICATION.

    % Obtain the absolute path of this driver file.
    thisFile = mfilename('fullpath');

    % Move upward three folder levels to obtain the Phase 2 project root.
    phase2Root = fileparts(fileparts(fileparts(thisFile)));

    % Add only the folders needed by this driver.
    addpath(fullfile(phase2Root,'code','models'));
    addpath(fullfile(phase2Root,'code','analysis'));
    addpath(fullfile(phase2Root,'code','simulation'));

    % Create the output directory for simulation figures when necessary.
    figureDir = fullfile(phase2Root,'figures','simulation');
    if ~isfolder(figureDir), mkdir(figureDir); end

    % Run each verification example and store its returned summary.
    results = struct();
    results.gbm = gbmExamples(figureDir);
    results.logistic = logisticExample(figureDir);
    results.strong_allee = strongAlleeExample(figureDir);
    results.square_root = squareRootExample(figureDir);

    % Print a compact summary to the MATLAB Command Window.
    fprintf('\nSimulator verification summary\n');

    fprintf('  GBM strong order: EM %.3f; Milstein %.3f\n', ...
        results.gbm.em_order,results.gbm.milstein_order);

    fprintf('  Logistic final means [EM Milstein Ozaki]: %s\n', ...
        mat2str(results.logistic.final_means,4));

    fprintf('  Strong-Allee final means [below above]: %s\n', ...
        mat2str(results.strong_allee.final_means,4));

    fprintf('  Square-root final absorption fractions:\n');
    disp(results.square_root.absorption_fraction_table);
end


function results = gbmExamples(figureDir)
%GBMEXAMPLES Verify paths, moments, and strong convergence for GBM.
%
%   Geometric Brownian motion is
%
%       dX_t = r X_t dt + tau X_t dW_t,
%
%   with exact solution
%
%       X_t = x0 exp((r-tau^2/2)t + tau W_t)
%
%   and exact mean
%
%       E[X_t] = x0 exp(rt).
%
%   This example first compares sample paths and Monte Carlo means from the
%   three numerical methods. It then estimates the terminal strong-convergence
%   orders of Euler--Maruyama and Milstein using shared Brownian paths.

    % Model parameters and final time.
    x0 = 1;
    r = 0.3;
    tau = 0.35;
    T = 2;

    % GBM coefficient functions.
    b = @(x,theta) theta(1).*x;
    sigma = @(x,theta) theta(2).*x;

    % State derivatives required by Ozaki and Milstein.
    bx = @(x,theta) theta(1)+zeros(size(x));
    sigmax = @(x,theta) theta(2)+zeros(size(x));

    % Fine time grid and number of Monte Carlo paths.
    t = linspace(0,T,1001)';
    M = 1200;

    % Generate one shared Brownian-increment matrix.
    rng(11,'twister');
    dW = randn(numel(t)-1,M).*sqrt(diff(t));

    % Supply the same increments to every numerical method.
    opts = struct('brownian_increments',dW);

    methods = {'EM','Milstein','Ozaki'};
    simulations = cell(1,3);

    % Simulate all three methods with identical Brownian paths.
    for k = 1:3
        simulations{k} = simulateSDE( ...
            b,sigma,bx,sigmax,x0,t,[r,tau],M, ...
            methods{k},11,'truncate_zero',opts);
    end

    % Exact GBM first moment.
    exactMean = x0.*exp(r.*t);

    % Create a four-panel figure:
    % three method panels plus one mean-error panel.
    f = newFigure([100,100,1200,760]);
    tiledlayout(f,2,2,'Padding','compact','TileSpacing','compact');

    for k = 1:3
        nexttile;
        hold on;

        % Plot eight representative sample paths.
        plot(t,simulations{k}.paths(:,1:8),'LineWidth',0.65);

        % Plot the Monte Carlo mean.
        plot(t,mean(simulations{k}.paths,2),'k','LineWidth',2.0);

        % Plot the exact mean for comparison.
        plot(t,exactMean,'--','Color',[0.85,0.15,0.1], ...
            'LineWidth',1.7);

        xlabel('Time');
        ylabel('Cell-count scale');
        title(methods{k});
        grid on;

        % Add one legend only to the first panel to reduce clutter.
        if k==1
            legend({'sample paths','','','','','','','', ...
                'Monte Carlo mean','exact mean'}, ...
                'Location','northwest');
        end
    end

    % Plot method-specific Monte Carlo mean errors.
    nexttile;
    hold on;

    for k = 1:3
        plot(t,mean(simulations{k}.paths,2)-exactMean, ...
            'LineWidth',1.5);
    end

    yline(0,'k:');
    xlabel('Time');
    ylabel('Mean error');
    title('Mean minus exact GBM mean');
    grid on;
    legend(methods,'Location','best');

    sgtitle('Geometric Brownian motion: paths and first moment');

    % Export both raster and vector versions, then close the hidden figure.
    saveFigurePair(f,figureDir,'gbm_paths_and_moments');
    close(f);

    % Estimate strong-convergence errors and empirical orders.
    [steps,emError,milsteinError,emOrder,milsteinOrder] = ...
        gbmStrongConvergence(b,sigma,bx,sigmax,x0,r,tau);

    % Plot the strong-error curves on logarithmic axes.
    f = newFigure([100,100,760,580]);

    loglog(steps,emError,'o-','LineWidth',1.8,'MarkerSize',7);
    hold on;

    loglog(steps,milsteinError,'s-','LineWidth',1.8, ...
        'MarkerSize',7);

    % Reference slope 1/2 through the final EM error point.
    loglog(steps,emError(end).*(steps./steps(end)).^0.5, ...
        'k--','LineWidth',1.2);

    % Reference slope 1 through the final Milstein error point.
    loglog(steps,milsteinError(end).*(steps./steps(end)), ...
        'k:','LineWidth',1.5);

    % Display the finest step size on the right.
    set(gca,'XDir','reverse');
    grid on;

    xlabel('Step size \Deltat');
    ylabel('Mean absolute terminal strong error');

    title(sprintf( ...
        'GBM strong convergence: EM %.2f, Milstein %.2f', ...
        emOrder,milsteinOrder));

    legend('Euler-Maruyama','Milstein','slope 1/2','slope 1', ...
        'Location','southeast');

    saveFigurePair(f,figureDir,'gbm_strong_convergence');
    close(f);

    % Return only the numerical convergence summary.
    results = struct( ...
        'em_order',emOrder, ...
        'milstein_order',milsteinOrder, ...
        'step_sizes',steps, ...
        'em_errors',emError, ...
        'milstein_errors',milsteinError);
end


function [steps,emError,milsteinError,emOrder,milsteinOrder] = ...
        gbmStrongConvergence(b,sigma,bx,sigmax,x0,r,tau)
%GBMSTRONGCONVERGENCE Estimate terminal strong-convergence orders.
%
%   The test constructs Brownian motion on one very fine grid and aggregates
%   those increments into several coarser grids. Consequently, every method
%   and every time-step level uses the same underlying Brownian paths.
%
%   The terminal exact GBM solution is evaluated from the total Brownian
%   increment, and the error metric is
%
%       mean(abs(X_numerical(T)-X_exact(T))).
%
%   A log--log linear fit estimates the order p in
%
%       error approximately C*(Delta t)^p.

    % Test horizon, sample size, fine-grid size, and coarse-grid levels.
    T = 1;
    M = 3500;
    nFine = 1024;
    levels = [16,32,64,128,256];

    % Fine Brownian increments shared across all levels.
    rng(2026,'twister');
    dWFine = sqrt(T/nFine).*randn(nFine,M);

    % Exact GBM terminal values for the same Brownian paths.
    exact = x0.*exp( ...
        (r-0.5*tau^2).*T + tau.*sum(dWFine,1));

    % Allocate error arrays.
    emError = zeros(size(levels));
    milsteinError = zeros(size(levels));

    for k = 1:numel(levels)

        % Number of coarse steps and number of fine increments per block.
        N = levels(k);
        block = nFine/N;

        % Sum consecutive fine increments to form the coarse increments.
        dW = squeeze(sum(reshape(dWFine,block,N,M),1));

        % Coarse time grid.
        t = linspace(0,T,N+1)';

        % Force both methods to use the same coarse increments.
        opts = struct('brownian_increments',dW);

        em = simulateSDE( ...
            b,sigma,bx,sigmax,x0,t,[r,tau],M, ...
            'EM',1,'none',opts);

        mi = simulateSDE( ...
            b,sigma,bx,sigmax,x0,t,[r,tau],M, ...
            'Milstein',1,'none',opts);

        % Mean absolute terminal strong errors.
        emError(k) = mean(abs(em.paths(end,:)-exact));
        milsteinError(k) = mean(abs(mi.paths(end,:)-exact));
    end

    % Time-step sizes corresponding to the tested levels.
    steps = T./levels;

    % Estimate slopes in log(error) versus log(step size).
    fitEM = polyfit(log(steps),log(emError),1);
    fitMilstein = polyfit(log(steps),log(milsteinError),1);

    emOrder = fitEM(1);
    milsteinOrder = fitMilstein(1);
end


function results = logisticExample(figureDir)
%LOGISTICEXAMPLE Compare three methods for stochastic logistic growth.
%
%   The example loads registry model M02 from Layer 1, uses the parameter
%   convention theta=[r,c,tau], and derives
%
%       K = r/c.
%
%   Each method uses its own seed in this illustration, so this panel compares
%   method-level Monte Carlo behavior rather than individual pathwise
%   differences under shared noise.

    % Retrieve M02 from the Layer 1 model registry.
    registry = getModelRegistry('layer1','c');
    model = registry(2);

    % Parameters [r,c,tau] and derived carrying scale.
    theta = [0.4,0.004,0.12];
    K = theta(1)/theta(2);

    % Time grid, path count, and methods.
    t = (0:0.01:12)';
    M = 900;
    methods = {'EM','Milstein','Ozaki'};

    paths = cell(1,3);
    finalMeans = zeros(1,3);

    % Simulate each method.
    for k = 1:3
        out = simulateSDE( ...
            model.drift_handle, ...
            model.diffusion_handle, ...
            model.drift_derivative_handle, ...
            model.diffusion_derivative_handle, ...
            20,t,theta,M,methods{k},30+k,'truncate_zero');

        paths{k} = out.paths;
        finalMeans(k) = mean(out.paths(end,:));
    end

    % Plot the Monte Carlo mean from each method.
    f = newFigure([100,100,880,600]);
    hold on;

    colors = lines(3);

    for k = 1:3
        plot(t,mean(paths{k},2), ...
            'Color',colors(k,:),'LineWidth',2);
    end

    % Add the deterministic carrying scale for reference.
    yline(K,'k--','K=r/c','LineWidth',1.4);

    xlabel('Time');
    ylabel('Mean state');
    grid on;

    title('Stochastic logistic model (M02, \gamma=1)');

    legend([methods,{'derived K'}],'Location','southeast');

    saveFigurePair(f,figureDir,'logistic_method_comparison');
    close(f);

    % Return model parameters and final method means.
    results = struct( ...
        'theta',theta, ...
        'derived_K',K, ...
        'final_means',finalMeans);
end


function results = strongAlleeExample(figureDir)
%STRONGALLEEEXAMPLE Contrast starts below and above the Allee threshold.
%
%   The example loads Layer 1 model M07, whose parameter convention is
%
%       theta=[r,c,A,tau].
%
%   It compares x0=10 below A=20 with x0=35 above A. The visualization uses
%   the median and a 10th--90th percentile band rather than plotting hundreds
%   of individual paths.

    % Retrieve M07 from the Layer 1 registry.
    registry = getModelRegistry('layer1','c');
    model = registry(7);

    % Parameters and derived characteristic levels.
    theta = [0.05,0.0005,20,0.02];
    K = theta(1)/theta(2);
    A = theta(3);

    % Fine time grid and number of paths.
    t = (0:0.001:2)';
    M = 900;

    % One initial condition below A and one above A.
    starts = [10,35];

    outputs = cell(1,2);
    finalMeans = zeros(1,2);

    % Use Milstein and an absorbing zero boundary.
    for k = 1:2
        outputs{k} = simulateSDE( ...
            model.drift_handle, ...
            model.diffusion_handle, ...
            model.drift_derivative_handle, ...
            model.diffusion_derivative_handle, ...
            starts(k),t,theta,M, ...
            'Milstein',90+k,'absorb_zero');

        finalMeans(k) = mean(outputs{k}.paths(end,:));
    end

    % Plot percentile bands and medians.
    f = newFigure([100,100,900,620]);
    hold on;

    colors = [0.15,0.45,0.75;0.85,0.35,0.1];

    for k = 1:2
        [lo,med,hi] = pathBands(outputs{k}.paths);

        fill([t;flipud(t)],[lo;flipud(hi)],colors(k,:), ...
            'FaceAlpha',0.16,'EdgeColor','none');

        plot(t,med,'Color',colors(k,:),'LineWidth',2);
    end

    % Mark the Allee threshold and carrying scale.
    yline(A,'k:','A','LineWidth',1.4);
    yline(K,'k--','K=r/c','LineWidth',1.4);

    xlabel('Time');
    ylabel('State');
    grid on;

    title('Strong-Allee logistic model (M07): below versus above A');

    legend( ...
        '10--90% band, x_0=10', ...
        'median, x_0=10', ...
        '10--90% band, x_0=35', ...
        'median, x_0=35', ...
        'A','K', ...
        'Location','eastoutside');

    saveFigurePair(f,figureDir,'strong_allee_threshold');
    close(f);

    results = struct( ...
        'theta',theta, ...
        'derived_K',K, ...
        'A',A, ...
        'final_means',finalMeans);
end


function results = squareRootExample(figureDir)
%SQUAREROOTEXAMPLE Compare zero-boundary treatments for gamma=1/2.
%
%   The example uses Layer 2 model M01 with square-root diffusion. It runs
%   each of three numerical methods under each of three boundary treatments:
%
%       methods:
%           EM, Milstein, Ozaki
%
%       treatments:
%           absorb_zero, truncate_zero, reflect_zero
%
%   All nine simulations use exactly the same Brownian increments, making
%   the comparison pathwise and reproducible.

    % Retrieve Layer 2 M01.
    registry = getModelRegistry('layer2','c');
    model = registry(1);

    % Parameters [r,tau], low initial state, time grid, and sample size.
    theta = [0.05,1.0];
    x0 = 0.2;
    t = (0:0.001:1.2)';
    M = 1800;

    methods = {'EM','Milstein','Ozaki'};
    treatments = {'absorb_zero','truncate_zero','reflect_zero'};

    % Rows correspond to methods; columns correspond to treatments.
    fractions = zeros(3,3);
    outputs = cell(3,3);

    % Shared Brownian increments for all nine simulations.
    rng(72,'twister');
    dW = randn(numel(t)-1,M).*sqrt(diff(t));
    opts = struct('brownian_increments',dW);

    for i = 1:3
        for j = 1:3

            outputs{i,j} = simulateSDE( ...
                model.drift_handle, ...
                model.diffusion_handle, ...
                model.drift_derivative_handle, ...
                model.diffusion_derivative_handle, ...
                x0,t,theta,M,methods{i},72,treatments{j},opts);

            % Fraction exactly equal to zero at the final time.
            fractions(i,j) = mean(outputs{i,j}.paths(end,:)==0);
        end
    end

    % Build a two-panel figure.
    f = newFigure([100,100,1120,670]);
    tiledlayout(f,1,2,'Padding','compact','TileSpacing','compact');

    % Left panel: five EM paths under each boundary convention.
    nexttile;
    hold on;

    colors = lines(3);
    legendHandles = gobjects(1,3);

    for j = 1:3
        % Blend each color with gray to create a pale path color.
        pale = 0.58.*ones(1,3)+0.42.*colors(j,:);

        h = plot(t,outputs{1,j}.paths(:,1:5), ...
            'Color',pale,'LineWidth',0.7);

        % Save one representative line handle for the legend.
        legendHandles(j) = h(1);
    end

    xlabel('Time');
    ylabel('State');
    grid on;

    title('EM paths under three zero-boundary rules');

    legend(legendHandles,{'absorb','truncate','reflect'}, ...
        'Location','northeast');

    % Right panel: final exact-zero fractions for all method/treatment pairs.
    nexttile;

    bar(fractions);
    ylim([0,1]);
    grid on;

    xticklabels(methods);
    ylabel('Fraction exactly zero at final time');

    title('\gamma=1/2: numerical boundary consequences');

    legend(treatments,'Interpreter','none','Location','northwest');

    sgtitle('Square-root noise and the attainable zero boundary');

    saveFigurePair(f,figureDir,'square_root_boundary_treatments');
    close(f);

    % Compare the theoretical boundary classifications at gamma=1/2 and 1.
    half = boundaryClassification('M01',theta,0.5);
    one = boundaryClassification('M01',theta,1);

    % Add readable row and column labels to the fraction matrix.
    fractionTable = array2table(fractions, ...
        'RowNames',methods, ...
        'VariableNames', ...
        {'absorb_zero','truncate_zero','reflect_zero'});

    results = struct( ...
        'theta',theta, ...
        'absorption_fractions',fractions, ...
        'absorption_fraction_table',fractionTable, ...
        'gamma_half_attainable',half.attainable_in_finite_time, ...
        'gamma_one_attainable',one.attainable_in_finite_time);
end


function [lo,med,hi] = pathBands(paths)
%PATHBANDS Compute empirical 10th, 50th, and 90th percentile paths.
%
%   paths has one time point per row and one Monte Carlo path per column.
%   The function sorts each row independently and selects order statistics.
%
%   The indices are rounded rather than interpolated, so these are empirical
%   order-statistic bands rather than MATLAB interpolated quantiles.

    % Sort the path values independently at every time.
    ordered = sort(paths,2);

    % Number of Monte Carlo paths.
    M = size(paths,2);

    % Select approximate 10th, 50th, and 90th percentile order statistics.
    lo = ordered(:,max(1,round(0.1*M)));
    med = ordered(:,max(1,round(0.5*M)));
    hi = ordered(:,min(M,round(0.9*M)));
end


function f = newFigure(position)
%NEWFIGURE Create a hidden white-background figure.
%
%   position is the standard MATLAB figure-position vector
%
%       [left,bottom,width,height].
%
%   Visible='off' allows the driver to run without displaying windows.

    f = figure( ...
        'Color','w', ...
        'Position',position, ...
        'Visible','off');
end


function saveFigurePair(f,folder,baseName)
%SAVEFIGUREPAIR Export one figure as PNG and vector PDF.
%
%   The PNG is saved at 180 dots per inch. The PDF uses vector content so
%   lines and text remain sharp when enlarged.

    exportgraphics( ...
        f, ...
        fullfile(folder,[baseName '.png']), ...
        'Resolution',180);

    exportgraphics( ...
        f, ...
        fullfile(folder,[baseName '.pdf']), ...
        'ContentType','vector');
end
