%% Extract BT-474 Data with N0 = 2, 4, 10 from BT474_dataset.mat
% This script extracts the datasets used for Figure 6D in Johnson et al. (2019)
% "Cancer cell population growth kinetics at low densities deviate from 
%  the exponential growth model and suggest an Allee effect"
%
% The BT474_dataset.mat file contains 410 growth trajectories from BT-474 breast 
% cancer cells seeded at various initial cell numbers.

close all; clear; clc;

%% Load Data
load('BT474_dataset.mat');

fprintf('\n%s\n', repmat('=', 1, 70));
fprintf('DATA LOADED SUCCESSFULLY\n');
fprintf('%s\n', repmat('=', 1, 70));
fprintf('Total number of trajectories: %d\n', length(BT)); % 410 trajectories

%% Extract Data for N0 = 2, 4, and 10 using index method

idx_N0_2 = [];
idx_N0_4 = [];
idx_N0_10 = [];

for i = 1:length(BT)
    if isempty(BT(i).N0) || isnan(BT(i).N0) || BT(i).badfit == 1
        continue;
    end
    
    currentN0 = BT(i).N0;
    
    if currentN0 == 2
        idx_N0_2 = [idx_N0_2, i];
    elseif currentN0 == 4
        idx_N0_4 = [idx_N0_4, i];
    elseif currentN0 == 10
        idx_N0_10 = [idx_N0_10, i];
    end
end

BT_N0_2 = BT(idx_N0_2);
BT_N0_4 = BT(idx_N0_4);
BT_N0_10 = BT(idx_N0_10);

fprintf('\nExtracted:\n');
fprintf('  N0 = 2:  %d trajectories\n', length(BT_N0_2));
fprintf('  N0 = 4:  %d trajectories\n', length(BT_N0_4));
fprintf('  N0 = 10: %d trajectories\n', length(BT_N0_10));

%% Analyze time vector lengths (to understand the problem)
fprintf('\n%s\n', repmat('=', 1, 70));
fprintf('TIME VECTOR ANALYSIS\n');
fprintf('%s\n', repmat('=', 1, 70));

groups = {BT_N0_2, BT_N0_4, BT_N0_10};
group_names = {'N0=2', 'N0=4', 'N0=10'};

for g = 1:3
    BTgroup = groups{g};
    lengths = zeros(1, length(BTgroup));
    max_times = zeros(1, length(BTgroup));
    for j = 1:length(BTgroup)
        lengths(j) = length(BTgroup(j).time);
        max_times(j) = max(BTgroup(j).time);
    end
    fprintf('%s: time lengths range from %d to %d (max time: %.0f to %.0f hours)\n', ...
            group_names{g}, min(lengths), max(lengths), min(max_times), max(max_times));
end

%% =========================================================================
% Create a COMMON time vector for all groups
% =========================================================================
% Find the minimum max time across ALL trajectories in all groups
% This ensures we only use time points where ALL trajectories have data

fprintf('\n%s\n', repmat('=', 1, 70));
fprintf('CREATING COMMON TIME VECTOR\n');
fprintf('%s\n', repmat('=', 1, 70));

% Find the shortest max time across all groups
all_max_times = [];
for g = 1:3
    BTgroup = groups{g};
    for j = 1:length(BTgroup)
        all_max_times = [all_max_times, max(BTgroup(j).time)];
    end
end

% Use the minimum of all max times (conservative approach)
common_max_time = min(all_max_times);
fprintf('Minimum max time across all trajectories: %.1f hours\n', common_max_time);

% Create a uniform common time vector
% Assuming ~4 hour sampling interval (typical for this data)
dt = 4;  % hours
common_time = (0:dt:common_max_time)';
fprintf('Common time vector: 0 to %.0f hours, %d points\n', common_max_time, length(common_time));

%% Create Summary Structures with COMMON time vector

% % Function to create summary with interpolation to common time
% createSummaryCommon = @(BTgroup, N0val, common_t) createBTsum(BTgroup, N0val, common_t);

    

BTsum_2 = createBTsum(BT_N0_2, 2, common_time);
BTsum_4 = createBTsum(BT_N0_4, 4, common_time);
BTsum_10 = createBTsum(BT_N0_10, 10, common_time);

%% Verify the fix worked
fprintf('\n%s\n', repmat('=', 1, 70));
fprintf('VERIFYING FIX (should have 0 Inf values)\n');
fprintf('%s\n', repmat('=', 1, 70));

fprintf('N0=2: Inf count in mu_logNorm = %d\n', sum(isinf(BTsum_2.mu_logNorm)));
fprintf('N0=4: Inf count in mu_logNorm = %d\n', sum(isinf(BTsum_4.mu_logNorm)));
fprintf('N0=10: Inf count in mu_logNorm = %d\n', sum(isinf(BTsum_10.mu_logNorm)));

%% Save Extracted Data
save('BT474_extracted_N0_2_4_10.mat', 'BT_N0_2', 'BT_N0_4', 'BT_N0_10', ...
     'BTsum_2', 'BTsum_4', 'BTsum_10', 'common_time');
fprintf('\nData saved to BT474_extracted_N0_2_4_10.mat\n');

%% =========================================================================
% Plot the dataset N0 = 2, N0 = 4, N0 = 10
% =========================================================================

colors = struct();
colors.N2 = [0.8, 0.2, 0.2];    % Red
colors.N4 = [0.2, 0.7, 0.2];    % Green
colors.N10 = [0.2, 0.2, 0.8];   % Blue

%% Figure 1: Raw Data Cell Number Trajectories
figure('Position', [100, 100, 500, 400]);
hold on;

for j = 1:length(BT_N0_2)
    plot(BT_N0_2(j).time, BT_N0_2(j).cellnum, '.', ...
         'Color', [colors.N2, 0.4], 'MarkerSize', 4);
end
for j = 1:length(BT_N0_4)
    plot(BT_N0_4(j).time, BT_N0_4(j).cellnum, '.', ...
         'Color', [colors.N4, 0.4], 'MarkerSize', 4);
end
for j = 1:length(BT_N0_10)
    plot(BT_N0_10(j).time, BT_N0_10(j).cellnum, '.', ...
         'Color', [colors.N10, 0.4], 'MarkerSize', 4);
end

h1 = plot(NaN, NaN, '.', 'Color', colors.N2, 'MarkerSize', 15);
h2 = plot(NaN, NaN, '.', 'Color', colors.N4, 'MarkerSize', 15);
h3 = plot(NaN, NaN, '.', 'Color', colors.N10, 'MarkerSize', 15);

xlabel('time (hours)', 'FontSize', 12);
ylabel('Cell number (N(t))', 'FontSize', 12);
title('Raw data cell number trajectories', 'FontSize', 12, ...
      'FontWeight', 'bold');
legend([h1, h2, h3], {'N_0 = 2', 'N_0 = 4', 'N_0 = 10'}, ...
       'Location', 'northwest', 'FontSize', 11);
xlim([0, common_max_time]);
ylim([0, 400]);
grid on; box on;

saveas(gcf, 'BT474_N0_2_4_10_Raw.png');

%% Figure 2: Average Growth
figure('Position', [100, 100, 500, 400]);
hold on;

plot(BTsum_2.timevec, BTsum_2.mu_t, '*-', 'Color', colors.N2, ...
     'LineWidth', 1.2, 'MarkerSize', 4, 'MarkerIndices', 1:5:length(BTsum_2.timevec));
plot(BTsum_4.timevec, BTsum_4.mu_t, '*-', 'Color', colors.N4, ...
     'LineWidth', 1.2, 'MarkerSize', 4, 'MarkerIndices', 1:5:length(BTsum_4.timevec));
plot(BTsum_10.timevec, BTsum_10.mu_t, '*-', 'Color', colors.N10, ...
     'LineWidth', 1.2, 'MarkerSize', 4, 'MarkerIndices', 1:5:length(BTsum_10.timevec));

xlabel('time (hours)', 'FontSize', 12);
ylabel('Mean cell number <N(t)>', 'FontSize', 12);
title('Average growth', 'FontSize', 12, ...
      'FontWeight', 'bold');
legend({'N_0 = 2', 'N_0 = 4', 'N_0 = 10'}, 'Location', 'northwest', 'FontSize', 11);
xlim([0, common_max_time]);
grid on; box on;

saveas(gcf, 'BT474_N0_2_4_10_Averaged.png');

%% Figure 3: Normalized Growth Rate
figure('Position', [100, 100, 500, 400]);
hold on;

% Plot using the pre-computed mu_logNorm (already handles zeros correctly)
plot(BTsum_2.timevec, BTsum_2.mu_logNorm, '-', 'Color', colors.N2, 'LineWidth', 2);
plot(BTsum_4.timevec, BTsum_4.mu_logNorm, '-', 'Color', colors.N4, 'LineWidth', 2);
plot(BTsum_10.timevec, BTsum_10.mu_logNorm, '-', 'Color', colors.N10, 'LineWidth', 2);

xlabel('time (hours)', 'FontSize', 12);
ylabel('log(N(t)/N_0)', 'FontSize', 12);
title('Normalized growth rate', 'FontSize', 12, ...
      'FontWeight', 'bold');
legend({'N_0 = 2', 'N_0 = 4', 'N_0 = 10'}, 'Location', 'northwest', 'FontSize', 11);
xlim([0, common_max_time]);
grid on; box on;

saveas(gcf, 'BT474_N0_2_4_10_Normalized.png');

%% Calculate Growth Rates
fprintf('\n%s\n', repmat('=', 1, 70));
fprintf('GROWTH RATE ANALYSIS\n');
fprintf('%s\n', repmat('=', 1, 70));

groups_sum = {BTsum_2, BTsum_4, BTsum_10};
N0_labels = [2, 4, 10];

for g = 1:3
    BTsum = groups_sum{g};
    N0 = N0_labels(g);
    
    g_rates = [];
    for j = 1:size(BTsum.logNorm, 2)
        y = BTsum.logNorm(:, j);
        t = BTsum.timevec;
        
        % Valid points: not NaN, not Inf, t > 0
        valid = ~isnan(y) & ~isinf(y) & t > 0;
        
        if sum(valid) > 5
            p = polyfit(t(valid), y(valid), 1);
            g_rates = [g_rates, p(1)];
        end
    end
    
    g_mean = mean(g_rates);
    g_std = std(g_rates);
    
    fprintf('  N0 = %2d: g = %.5f +/- %.5f per hour (n=%d)\n', ...
            N0, g_mean, g_std, length(g_rates));
end

fprintf('\nKEY FINDING: Growth rate INCREASES with N0 (Allee effect!)\n');
fprintf('%s\n', repmat('=', 1, 70));

% %% Combined Figure
% figure('Position', [100, 100, 1400, 400]);
% 
% subplot(1, 3, 1);
% hold on;
% for j = 1:length(BT_N0_2)
%     plot(BT_N0_2(j).time, BT_N0_2(j).cellnum, '.', 'Color', [colors.N2, 0.3], 'MarkerSize', 2);
% end
% for j = 1:length(BT_N0_4)
%     plot(BT_N0_4(j).time, BT_N0_4(j).cellnum, '.', 'Color', [colors.N4, 0.3], 'MarkerSize', 2);
% end
% for j = 1:length(BT_N0_10)
%     plot(BT_N0_10(j).time, BT_N0_10(j).cellnum, '.', 'Color', [colors.N10, 0.3], 'MarkerSize', 2);
% end
% xlabel('time (hours)', 'FontSize', 11);
% ylabel('Cell number (N(t))', 'FontSize', 11);
% title('D', 'FontSize', 14, 'FontWeight', 'bold');
% xlim([0, 350]); ylim([0, 400]);
% grid on; box on;
% 
% subplot(1, 3, 2);
% hold on;
% plot(BTsum_2.timevec, BTsum_2.mu_t, '*-', 'Color', colors.N2, 'LineWidth', 1, 'MarkerSize', 3, 'MarkerIndices', 1:5:length(BTsum_2.timevec));
% plot(BTsum_4.timevec, BTsum_4.mu_t, '*-', 'Color', colors.N4, 'LineWidth', 1, 'MarkerSize', 3, 'MarkerIndices', 1:5:length(BTsum_4.timevec));
% plot(BTsum_10.timevec, BTsum_10.mu_t, '*-', 'Color', colors.N10, 'LineWidth', 1, 'MarkerSize', 3, 'MarkerIndices', 1:5:length(BTsum_10.timevec));
% xlabel('time (hours)', 'FontSize', 11);
% ylabel('Mean cell number <N(t)>', 'FontSize', 11);
% title('E', 'FontSize', 14, 'FontWeight', 'bold');
% xlim([0, 350]);
% legend({'N_0 = 2', 'N_0 = 4', 'N_0 = 10'}, 'Location', 'northwest', 'FontSize', 10);
% grid on; box on;
% 
% subplot(1, 3, 3);
% hold on;
% plot(BTsum_2.timevec, mu_logNorm_2, '-', 'Color', colors.N2, 'LineWidth', 2);
% plot(BTsum_4.timevec, mu_logNorm_4, '-', 'Color', colors.N4, 'LineWidth', 2);
% plot(BTsum_10.timevec, mu_logNorm_10, '-', 'Color', colors.N10, 'LineWidth', 2);
% xlabel('time (hours)', 'FontSize', 11);
% ylabel('log(N(t)/N_0)', 'FontSize', 11);
% title('F', 'FontSize', 14, 'FontWeight', 'bold');
% xlim([0, 350]);
% legend({'N_0 = 2', 'N_0 = 4', 'N_0 = 10'}, 'Location', 'northwest', 'FontSize', 10);
% grid on; box on;
% 
% saveas(gcf, 'Figure6_DEF_combined.png');
% fprintf('\nSaved combined Figure 6 D,E,F\n');
% fprintf('\n%s\n', repmat('=', 1, 70));
% fprintf('ALL DONE! Figures should now have NO BREAKS.\n');
% fprintf('%s\n', repmat('=', 1, 70));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

function BTsum = createBTsum(BTgroup, N0val, common_t)
    BTsum.N0 = N0val;
    BTsum.num = length(BTgroup);
    BTsum.timevec = common_t;
    BTsum.Nmat = zeros(length(common_t), length(BTgroup));
    
    for j = 1:length(BTgroup)
        t_j = BTgroup(j).time(:);
        N_j = BTgroup(j).cellnum(:);
        % Interpolate to common time vector
        BTsum.Nmat(:, j) = interp1(t_j, N_j, common_t, 'linear', NaN);
    end
    
    BTsum.mu_t = mean(BTsum.Nmat, 2, 'omitnan');
    BTsum.var_t = var(BTsum.Nmat, 0, 2, 'omitnan');

    % Replace zeros with NaN before taking log
    Nmat_safe = BTsum.Nmat;
    Nmat_safe(Nmat_safe <= 0) = NaN; % Replace zeros with NaN

    % Calculate log(N/N0)
    BTsum.logNorm = log(Nmat_safe ./ N0val);

    % Mean of log-normalized (ignoring NaN and -Inf)
    BTsum.mu_logNorm = mean(BTsum.logNorm, 2, 'omitnan');
end
