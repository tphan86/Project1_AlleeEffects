function result = simulateSDE( ...
    b, sigma, bx, sigmax, x0, t, theta, M, method, seed, ...
    boundaryTreatment, options)
%SIMULATESDE High-level driver for reproducible scalar SDE simulation.
%
%   result = simulateSDE( ...
%       b, sigma, bx, sigmax, x0, t, theta, M, method, seed, ...
%       boundaryTreatment, options)
%
%   This function simulates M sample paths of the scalar Itô SDE
%
%       dX_t = b(X_t,theta) dt + sigma(X_t,theta) dW_t
%
%   on a user-supplied time grid. It acts as a common interface for three
%   numerical methods:
%
%       1. Euler--Maruyama;
%       2. Milstein;
%       3. Ozaki-style local linearization.
%
%   The function performs five main tasks:
%
%       1. validates all common inputs;
%       2. standardizes method and boundary-treatment names;
%       3. generates or accepts Brownian increments;
%       4. calls the selected low-level solver;
%       5. packages paths, metadata, and diagnostics into one result
%          structure.
%
%   Reproducibility is controlled by the integer random seed. When Brownian
%   increments are generated internally, MATLAB uses
%
%       rng(seed,'twister').
%
% -------------------------------------------------------------------------
% INPUTS
% -------------------------------------------------------------------------
%
%   b
%       Drift function handle:
%
%           driftValues = b(x,theta).
%
%       The low-level solver expects either one scalar or one value per path.
%
%   sigma
%       Diffusion function handle:
%
%           diffusionValues = sigma(x,theta).
%
%   bx
%       Derivative of the drift with respect to x:
%
%           derivativeValues = bx(x,theta).
%
%       This input is required only for the Ozaki method. It is intentionally
%       unused by Euler--Maruyama and Milstein, so [] may be supplied for
%       those methods.
%
%   sigmax
%       Derivative of the diffusion with respect to x:
%
%           derivativeValues = sigmax(x,theta).
%
%       This input is required only for Milstein. It is intentionally unused
%       by Euler--Maruyama and Ozaki, so [] may be supplied for those methods.
%
%   x0
%       Initial state or states. It may be:
%
%           * one scalar shared by all M paths; or
%           * a vector with exactly M initial values.
%
%       The selected low-level solver validates the size.
%
%   t
%       Nonempty, strictly increasing simulation-time vector.
%
%       Both uniform and nonuniform grids are supported. At least two time
%       points are required.
%
%   theta
%       Real finite numeric parameter vector. It is converted to a row vector
%       and passed to all model coefficient functions.
%
%   M
%       Positive integer number of Monte Carlo paths.
%
%   method
%       Numerical method name. The following aliases are accepted:
%
%           Euler--Maruyama:
%               'EM'
%               'Euler'
%               'Euler-Maruyama'
%               'EulerMaruyama'
%
%           Milstein:
%               'Milstein'
%
%           Ozaki:
%               'Ozaki'
%               'Local-Linearization'
%               'LocalLinearization'
%
%       The canonical names stored in the output are:
%
%           'EM', 'Milstein', and 'Ozaki'.
%
%   seed
%       Nonnegative integer random seed.
%
%       The seed is applied even when prescribed Brownian increments are
%       supplied. In that case it is retained as metadata, but it does not
%       alter the supplied increments.
%
%   boundaryTreatment
%       Zero-boundary convention. Accepted values are:
%
%           'none'
%           'absorb_zero'
%           'truncate_zero'
%           'reflect_zero'
%
%       The value is normalized to lowercase before it is passed to the
%       selected solver.
%
%   options
%       Optional scalar structure. If omitted or empty, the function uses an
%       empty structure.
%
%       Supported fields:
%
%       options.brownian_increments
%           Prescribed Brownian-increment matrix with size
%
%               [numel(t)-1,M].
%
%           When this field is present and nonempty, the supplied increments
%           are used instead of random increments generated inside the
%           function.
%
%           This is especially useful for:
%
%               * pathwise comparisons of numerical methods;
%               * strong-convergence tests;
%               * exact repetition of a particular Brownian realization.
%
%           The code checks dimensions, reality, and finiteness. It cannot
%           verify whether one particular realization has the theoretically
%           correct variance.
%
%       options.store_brownian_increments
%           Logical or numeric scalar. Default: false.
%
%           If true, the increments actually used are included in
%
%               result.brownian_increments.
%
% -------------------------------------------------------------------------
% OUTPUT
% -------------------------------------------------------------------------
%
%   result
%       Structure with these fields:
%
%       result.time
%           Column vector of simulation times.
%
%       result.paths
%           Matrix of size [numel(t),M]. Time runs down rows and paths run
%           across columns.
%
%       result.method
%           Canonical method name.
%
%       result.parameters
%           Parameter row vector used in the simulation.
%
%       result.boundary_treatment
%           Canonical boundary-treatment name.
%
%       result.random_seed
%           Stored random seed.
%
%       result.number_of_paths
%           Number M of simulated paths.
%
%       result.brownian_increment_source
%           'rng' when increments were generated internally, or 'provided'
%           when options.brownian_increments was used.
%
%       result.diagnostics
%           Diagnostic structure returned by the selected low-level solver.
%
%       result.brownian_increments
%           Present only when options.store_brownian_increments is true.
%
% -------------------------------------------------------------------------
% EXAMPLE 1: EULER--MARUYAMA
% -------------------------------------------------------------------------
%
%       r = 0.08;
%       K = 500;
%       tau = 0.30;
%       gamma = 0.75;
%       theta = [r,K,tau,gamma];
%
%       b = @(x,theta) ...
%           theta(1).*x.*(1-x./theta(2));
%
%       sigma = @(x,theta) ...
%           theta(3).*max(x,0).^theta(4);
%
%       t = 0:0.05:100;
%       M = 1000;
%
%       result = simulateSDE( ...
%           b,sigma,[],[],10,t,theta,M, ...
%           'EM',123,'absorb_zero',struct());
%
%       plot(result.time,result.paths(:,1:10));
%       xlabel('Time');
%       ylabel('Tumor population');
%
% -------------------------------------------------------------------------
% EXAMPLE 2: MILSTEIN WITH STORED INCREMENTS
% -------------------------------------------------------------------------
%
%       sigmax = @(x,theta) ...
%           theta(3).*theta(4).*x.^(theta(4)-1);
%
%       options = struct();
%       options.store_brownian_increments = true;
%
%       result = simulateSDE( ...
%           b,sigma,[],sigmax,10,t,theta,M, ...
%           'Milstein',123,'absorb_zero',options);
%
%       size(result.brownian_increments)
%
% -------------------------------------------------------------------------
% EXAMPLE 3: OZAKI LOCAL LINEARIZATION
% -------------------------------------------------------------------------
%
%       bx = @(x,theta) ...
%           theta(1).*(1-2*x./theta(2));
%
%       result = simulateSDE( ...
%           b,sigma,bx,[],10,t,theta,M, ...
%           'Ozaki',123,'absorb_zero',struct());
%
%       disp(result.diagnostics);
%
% -------------------------------------------------------------------------
% EXAMPLE 4: PATHWISE COMPARISON USING SHARED INCREMENTS
% -------------------------------------------------------------------------
%
%       dt = diff(t);
%       rng(50);
%       sharedDW = sqrt(dt(:)).*randn(numel(dt),M);
%
%       options = struct( ...
%           'brownian_increments',sharedDW, ...
%           'store_brownian_increments',false);
%
%       resultEM = simulateSDE( ...
%           b,sigma,[],[],10,t,theta,M, ...
%           'EM',50,'absorb_zero',options);
%
%       resultMilstein = simulateSDE( ...
%           b,sigma,[],sigmax,10,t,theta,M, ...
%           'Milstein',50,'absorb_zero',options);
%
%   Because both simulations receive exactly the same increments, differences
%   between their paths arise from the numerical formulas rather than from
%   different Brownian realizations.
%
% -------------------------------------------------------------------------
% NUMERICAL AND SOFTWARE NOTES
% -------------------------------------------------------------------------
%
%   1. Internally generated increments are formed by
%
%          dW = randn(nSteps,M).*sqrt(dt),
%
%      where dt is a column vector. This uses MATLAB implicit expansion and
%      therefore requires MATLAB R2016b or newer.
%
%   2. Only the derivative handle needed by the selected method is validated.
%
%   3. The selected boundary treatment is part of the numerical model and can
%      affect extinction probabilities, hitting times, and parameter fitting.
%
%   4. Reproducibility requires the same seed, time grid, parameters, method,
%      boundary treatment, random-number generator, and software environment.
%
% DEPENDENCIES
%
%   The following files must be available on the MATLAB path:
%
%       eulerMaruyama1D.m
%       milstein1D.m
%       ozaki1D.m
%       applyBoundaryTreatment.m
%
% See also EULERMARUYAMA1D, MILSTEIN1D, OZAKI1D, RNG.

    % Use an empty options structure when the optional input is omitted or [].
    if nargin < 12 || isempty(options), options = struct(); end

    % Validate the drift and diffusion handles required by every method.
    validateattributes(b,{'function_handle'},{'scalar'}, ...
        mfilename,'b',1);

    validateattributes(sigma,{'function_handle'},{'scalar'}, ...
        mfilename,'sigma',2);

    % Validate the common simulation inputs.
    validateattributes(t,{'numeric'}, ...
        {'vector','real','finite','nonempty','increasing'}, ...
        mfilename,'t',6);

    validateattributes(theta,{'numeric'}, ...
        {'vector','real','finite'},mfilename,'theta',7);

    validateattributes(M,{'numeric'}, ...
        {'scalar','integer','positive'},mfilename,'M',8);

    validateattributes(seed,{'numeric'}, ...
        {'scalar','integer','nonnegative'},mfilename,'seed',10);

    % options must be one scalar structure, not an array of structures.
    assert(isstruct(options) && isscalar(options), ...
        'simulateSDE:badOptions', ...
        'options must be a scalar structure.');

    % Standardize the time and parameter-vector orientations.
    t = double(t(:));
    theta = double(theta(:).');

    % At least one simulation interval is required.
    assert(numel(t)>=2,'simulateSDE:shortGrid', ...
        'The time grid needs at least two points.');

    % Normalize method and boundary names.
    method = canonicalMethod(method);
    boundaryTreatment = canonicalBoundary(boundaryTreatment);

    % Validate only the derivative needed by the selected method.
    switch method
        case "EM"
            % bx and sigmax are intentionally unused.

        case "Milstein"
            validateattributes(sigmax,{'function_handle'},{'scalar'}, ...
                mfilename,'sigmax',4);

        case "Ozaki"
            validateattributes(bx,{'function_handle'},{'scalar'}, ...
                mfilename,'bx',3);
    end

    % Initialize MATLAB's random-number generator.
    rng(double(seed),'twister');

    % Number and lengths of the simulation intervals.
    nSteps = numel(t)-1;
    dt = diff(t);

    % Use supplied Brownian increments when they are present and nonempty.
    if isfield(options,'brownian_increments') && ...
            ~isempty(options.brownian_increments)

        dW = double(options.brownian_increments);

        validateattributes(dW,{'numeric'}, ...
            {'2d','real','finite','size',[nSteps,M]}, ...
            mfilename,'options.brownian_increments');

        incrementsSource = "provided";

    else

        % Generate independent N(0,dt(n)) increments for every path.
        dW = randn(nSteps,M).*sqrt(dt);

        incrementsSource = "rng";
    end

    % Decide whether the increments should be retained in the output.
    storeIncrements = false;

    if isfield(options,'store_brownian_increments')

        validateattributes(options.store_brownian_increments, ...
            {'logical','numeric'},{'scalar'},mfilename, ...
            'options.store_brownian_increments');

        storeIncrements = logical( ...
            options.store_brownian_increments);
    end

    % Call the selected low-level numerical solver.
    switch method
        case "EM"
            [paths,diagnostics] = eulerMaruyama1D( ...
                b,sigma,x0,t,theta,dW,boundaryTreatment);

        case "Milstein"
            [paths,diagnostics] = milstein1D( ...
                b,sigma,sigmax,x0,t,theta,dW,boundaryTreatment);

        case "Ozaki"
            [paths,diagnostics] = ozaki1D( ...
                b,sigma,bx,x0,t,theta,dW,boundaryTreatment);
    end

    % Package paths, metadata, and diagnostics in a single structure.
    result = struct();
    result.time = t;
    result.paths = paths;
    result.method = char(method);
    result.parameters = theta;
    result.boundary_treatment = char(boundaryTreatment);
    result.random_seed = double(seed);
    result.number_of_paths = M;
    result.brownian_increment_source = char(incrementsSource);
    result.diagnostics = diagnostics;

    % Store the actual increments only when explicitly requested.
    if storeIncrements
        result.brownian_increments = dW;
    end
end


function method = canonicalMethod(value)
%CANONICALMETHOD Convert accepted aliases to one standard method name.

    % Convert the supplied value to trimmed uppercase text.
    key = upper(strtrim(char(string(value))));

    switch key
        case {'EM','EULER','EULER-MARUYAMA','EULERMARUYAMA'}
            method = "EM";

        case {'MILSTEIN'}
            method = "Milstein";

        case {'OZAKI','LOCAL-LINEARIZATION','LOCALLINEARIZATION'}
            method = "Ozaki";

        otherwise
            error('simulateSDE:badMethod', ...
                'method must be ''EM'', ''Milstein'', or ''Ozaki''.');
    end
end


function treatment = canonicalBoundary(value)
%CANONICALBOUNDARY Normalize and validate the boundary-treatment name.

    % Convert the supplied value to trimmed lowercase text.
    key = lower(strtrim(char(string(value))));

    switch key
        case {'none','absorb_zero','truncate_zero','reflect_zero'}
            treatment = string(key);

        otherwise
            error('simulateSDE:badBoundary', ...
                ['boundary treatment must be none, absorb_zero, ', ...
                 'truncate_zero, or reflect_zero.']);
    end
end
