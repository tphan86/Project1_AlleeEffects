function results = checkExistenceUniqueness(gammaValues)
%CHECKEXISTENCEUNIQUENESS Structural well-posedness audit for M01--M10.
%
% results = checkExistenceUniqueness(gammaValues) returns one table row per
% model and gamma. The primary parameterization c=r/K is assumed, with c>0
% for statements about logistic confinement. The c=0 nested limit is stated
% separately because M07 and M10 then inherit the explosion risk of M03 and
% M06, respectively.
%
% The audit distinguishes the convenient global linear-growth theorem from
% actual non-explosion. A dissipative superlinear drift fails absolute linear
% growth but can still be global by the Lyapunov/monotone condition
%   2*x*b(x) + sigma(x)^2 <= C*(1+x^2).

    if nargin < 1 || isempty(gammaValues)
        gammaValues = [0.5,0.75,1];
    end
    validateattributes(gammaValues,{'numeric'}, ...
        {'vector','real','finite','>=',0.5,'<=',1},mfilename,'gammaValues');
    gammaValues = unique(double(gammaValues(:).'));

    registry = getModelRegistry('layer3','c');
    nRows = 10*numel(gammaValues);
    model_id = strings(nRows,1);
    gamma = zeros(nRows,1);
    drift_locally_Lipschitz = true(nRows,1);
    diffusion_locally_Lipschitz_on_positive_interior = true(nRows,1);
    diffusion_Lipschitz_at_zero = false(nRows,1);
    diffusion_Holder_half_or_better = true(nRows,1);
    pathwise_unique_until_exit = true(nRows,1);
    absolute_linear_growth = false(nRows,1);
    large_state_degree = zeros(nRows,1);
    large_state_leading_sign = strings(nRows,1);
    global_nonexplosion_primary = false(nRows,1);
    conclusion = strings(nRows,1);
    caveat = strings(nRows,1);

    linearModels = [1,4,5];
    degree = [1,2,2,1,1,3,3,2,2,4];
    signAtInfinity = ["positive","negative if c>0","positive", ...
        "positive","positive","positive","negative if c>0", ...
        "negative if c>0","negative if c>0","negative if c>0"];
    nonexplosivePrimary = [true,true,false,true,true,false,true,true,true,true];

    row = 0;
    for g = gammaValues
        for j = 1:10
            row = row+1;
            model_id(row) = registry(j).model_id;
            gamma(row) = g;
            diffusion_Lipschitz_at_zero(row) = (g==1);
            absolute_linear_growth(row) = ismember(j,linearModels);
            large_state_degree(row) = degree(j);
            large_state_leading_sign(row) = signAtInfinity(j);
            global_nonexplosion_primary(row) = nonexplosivePrimary(j);

            if ismember(j,[3,6])
                conclusion(row) = "Unique nonnegative strong solution up to " + ...
                    "the explosion/zero hitting time; +Inf is an accessible " + ...
                    "exit in the superlinear positive regime.";
                caveat(row) = "A global solution requires localization or model modification.";
            elseif ismember(j,[2,7,8,9,10])
                conclusion(row) = "Local uniqueness plus a dissipative " + ...
                    "Lyapunov condition gives a global nonexplosive solution when c>0.";
                if ismember(j,[7,10])
                    caveat(row) = "At c=0 this becomes M03 or M06 and inherits " + ...
                        "its positive superlinear explosion risk.";
                else
                    caveat(row) = "At c=0 use the corresponding exponential nested model.";
                end
            else
                conclusion(row) = "Local uniqueness and global linear growth " + ...
                    "give a global nonexplosive solution.";
                caveat(row) = "No finite-time explosion under the stated parameter constraints.";
            end
        end
    end

    results = table(model_id,gamma,drift_locally_Lipschitz, ...
        diffusion_locally_Lipschitz_on_positive_interior, ...
        diffusion_Lipschitz_at_zero,diffusion_Holder_half_or_better, ...
        pathwise_unique_until_exit,absolute_linear_growth,large_state_degree, ...
        large_state_leading_sign,global_nonexplosion_primary,conclusion,caveat);
end
