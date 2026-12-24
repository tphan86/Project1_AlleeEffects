function clean = cleanBT474Data(raw, opts)
%CLEANBT474DATA Validate, summarize, and align BT-474 trajectories.
%
% clean = cleanBT474Data(raw) preserves every native observation, builds the
% common 4-hour grid shared by all selected wells, computes per-N0 summaries,
% and creates aligned matrices for exploratory plots.
%
% Options (fields of opts):
%   dt         expected sampling interval in hours (default 4)
%   log_floor  half-cell continuity floor for logarithms (default 0.5)
%
% Extinction is operationally recorded as a well that is ever observed at
% cell_count == 0. The source dieoff flag is retained separately because it
% does not mark every observed zero trajectory.

    if nargin < 2 || isempty(opts), opts = struct(); end
    if ~isfield(opts, 'dt'), opts.dt = 4; end
    if ~isfield(opts, 'log_floor'), opts.log_floor = 0.5; end
    validateattributes(opts.dt, {'numeric'}, {'scalar','positive','finite'});
    validateattributes(opts.log_floor, {'numeric'}, {'scalar','positive','finite'});

    assert(isstruct(raw) && isfield(raw, 'traj') && ~isempty(raw.traj), ...
        'cleanBT474Data:badInput', ...
        'Input must be the nonempty output of loadBT474Data.');

    traj = raw.traj;
    nTraj = numel(traj);
    startTimes = nan(nTraj,1);
    endTimes = nan(nTraj,1);
    nObsPerTrajectory = zeros(nTraj,1);
    zeroPointsPerTrajectory = zeros(nTraj,1);
    sourceDieoff = false(nTraj,1);
    zeroThenPositive = false(nTraj,1);
    dtUniform = true;
    originZero = true;
    allFinite = true;
    allNonnegative = true;
    allInteger = true;

    for i = 1:nTraj
        t = double(traj(i).time(:));
        x = double(traj(i).cellnum(:));
        assert(numel(t) == numel(x) && numel(t) >= 2, ...
            'cleanBT474Data:lengthMismatch', ...
            'Trajectory %d has invalid time/count lengths.', i);
        assert(all(diff(t) > 0), 'cleanBT474Data:timeOrder', ...
            'Trajectory %d times are not strictly increasing.', i);

        startTimes(i) = t(1);
        endTimes(i) = t(end);
        nObsPerTrajectory(i) = numel(x);
        zeroPointsPerTrajectory(i) = sum(x == 0);
        sourceDieoff(i) = ~isempty(traj(i).dieoff) && ...
            any(double(traj(i).dieoff(:)) == 1);
        firstZero = find(x == 0, 1, 'first');
        if ~isempty(firstZero) && firstZero < numel(x)
            zeroThenPositive(i) = any(x(firstZero+1:end) > 0);
        end

        dtUniform = dtUniform && all(abs(diff(t) - opts.dt) < 1e-10);
        originZero = originZero && abs(t(1)) < 1e-10;
        allFinite = allFinite && all(isfinite(t)) && all(isfinite(x));
        allNonnegative = allNonnegative && all(x >= 0);
        allInteger = allInteger && all(abs(x-round(x)) < 1e-10);
    end

    assert(allFinite, 'cleanBT474Data:nonfinite', ...
        'Non-finite time or count values were found.');
    assert(allNonnegative, 'cleanBT474Data:negativeCount', ...
        'Negative cell counts were found.');
    if ~dtUniform
        warning('cleanBT474Data:nonuniformGrid', ...
            'At least one trajectory does not use the expected %g-hour grid.', opts.dt);
    end
    if ~originZero
        warning('cleanBT474Data:nonzeroOrigin', ...
            'At least one trajectory does not begin at t=0.');
    end

    commonStart = max(startTimes);
    commonEnd = min(endTimes);
    commonTime = (commonStart:opts.dt:commonEnd).';
    nTime = numel(commonTime);

    alignedCounts = nan(nTime, nTraj);
    trajectoryN0 = zeros(1, nTraj);
    trajectoryIds = zeros(1, nTraj);
    for i = 1:nTraj
        t = double(traj(i).time(:));
        x = double(traj(i).cellnum(:));
        alignedCounts(:,i) = interp1(t, x, commonTime, 'linear', NaN);
        trajectoryN0(i) = double(traj(i).N0);
        trajectoryIds(i) = double(traj(i).trajectory_id);
    end
    assert(~any(isnan(alignedCounts), 'all'), ...
        'cleanBT474Data:alignmentMissing', ...
        'Unexpected missing value on the common grid.');

    alignedForLog = max(alignedCounts, opts.log_floor);
    alignedLogNormalized = log(alignedForLog ./ trajectoryN0);

    N0_list = unique(trajectoryN0);
    nGroups = numel(N0_list);
    groups = repmat(struct('N0',[],'n_wells',[],'trajectory_ids',[], ...
        'counts',[],'mean_count',[],'std_count',[], ...
        'mean_log_normalized',[]), 1, nGroups);

    n_wells = zeros(nGroups,1);
    n_observations = zeros(nGroups,1);
    time_min_hours = zeros(nGroups,1);
    time_max_hours = zeros(nGroups,1);
    end_time_min_hours = zeros(nGroups,1);
    end_time_max_hours = zeros(nGroups,1);
    n_extinction_wells = zeros(nGroups,1);
    n_source_dieoff_wells = zeros(nGroups,1);
    n_zero_points = zeros(nGroups,1);
    max_cell_count = zeros(nGroups,1);

    for g = 1:nGroups
        N0v = N0_list(g);
        idx = find(trajectoryN0 == N0v);
        groupCounts = alignedCounts(:,idx);
        groupLog = alignedLogNormalized(:,idx);

        groups(g).N0 = N0v;
        groups(g).n_wells = numel(idx);
        groups(g).trajectory_ids = trajectoryIds(idx);
        groups(g).counts = groupCounts;
        groups(g).mean_count = mean(groupCounts, 2, 'omitnan');
        groups(g).std_count = std(groupCounts, 0, 2, 'omitnan');
        groups(g).mean_log_normalized = mean(groupLog, 2, 'omitnan');

        n_wells(g) = numel(idx);
        n_observations(g) = sum(nObsPerTrajectory(idx));
        time_min_hours(g) = min(startTimes(idx));
        time_max_hours(g) = max(endTimes(idx));
        end_time_min_hours(g) = min(endTimes(idx));
        end_time_max_hours(g) = max(endTimes(idx));
        n_extinction_wells(g) = sum(zeroPointsPerTrajectory(idx) > 0);
        n_source_dieoff_wells(g) = sum(sourceDieoff(idx));
        n_zero_points(g) = sum(zeroPointsPerTrajectory(idx));
        groupMax = -Inf;
        for j = idx
            groupMax = max(groupMax, max(double(traj(j).cellnum(:))));
        end
        max_cell_count(g) = groupMax;
    end

    initial_condition = N0_list(:);
    summaryByN0 = table(initial_condition, n_wells, n_observations, ...
        time_min_hours, time_max_hours, end_time_min_hours, end_time_max_hours, ...
        n_extinction_wells, n_source_dieoff_wells, n_zero_points, max_cell_count);

    qc = struct();
    qc.n_trajectories = nTraj;
    qc.n_observations = sum(nObsPerTrajectory);
    qc.n_zero_points = sum(zeroPointsPerTrajectory);
    qc.n_log_floor_affected_native = sum(zeroPointsPerTrajectory);
    qc.n_log_floor_affected_common_grid = sum(alignedCounts < opts.log_floor, 'all');
    qc.n_extinction_wells_ever_zero = sum(zeroPointsPerTrajectory > 0);
    qc.n_source_dieoff_wells = sum(sourceDieoff);
    qc.n_zero_then_positive_wells = sum(zeroThenPositive);
    qc.expected_dt_hours = opts.dt;
    qc.dt_uniform = dtUniform;
    qc.origin_zero = originZero;
    qc.counts_all_finite = allFinite;
    qc.counts_all_nonnegative = allNonnegative;
    qc.counts_all_integer = allInteger;
    qc.native_end_time_min = min(endTimes);
    qc.native_end_time_max = max(endTimes);
    qc.common_start = commonStart;
    qc.common_end = commonEnd;

    clean = struct();
    clean.common_time = commonTime;
    clean.dt = opts.dt;
    clean.log_floor = opts.log_floor;
    clean.trajectory_ids = trajectoryIds;
    clean.trajectory_N0 = trajectoryN0;
    clean.aligned_counts = alignedCounts;
    clean.aligned_log_normalized = alignedLogNormalized;
    clean.groups = groups;
    clean.summary_by_N0 = summaryByN0;
    clean.qc = qc;

    fprintf('[cleanBT474Data] %d wells, %d observations, N0=%d..%d\n', ...
        nTraj, qc.n_observations, min(N0_list), max(N0_list));
    fprintf('  native endpoints %g..%g h | common grid %g:%g:%g (%d points)\n', ...
        qc.native_end_time_min, qc.native_end_time_max, ...
        commonStart, opts.dt, commonEnd, numel(commonTime));
    fprintf('  zeros=%d in %d wells | source dieoff flags=%d | zero then positive=%d\n', ...
        qc.n_zero_points, qc.n_extinction_wells_ever_zero, ...
        qc.n_source_dieoff_wells, qc.n_zero_then_positive_wells);
    disp(summaryByN0);
end
