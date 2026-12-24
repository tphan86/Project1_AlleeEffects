function tbl = makeTrajectoryTable(raw, logFloor)
%MAKETRAJECTORYTABLE Convert native BT-474 trajectories to a tidy long table.
%
% One row is one native observation. Raw cell_count values are never replaced.
% Separate columns show the half-cell floor used only for logarithms.

    if nargin < 2 || isempty(logFloor), logFloor = 0.5; end
    validateattributes(logFloor, {'numeric'}, {'scalar','positive','finite'});
    assert(isstruct(raw) && isfield(raw, 'traj'), ...
        'makeTrajectoryTable:badInput', ...
        'Input must be the output of loadBT474Data.');

    traj = raw.traj;
    nTraj = numel(traj);
    nRows = sum(arrayfun(@(z) numel(z.time), traj));

    trajectory_id = zeros(nRows,1);
    source_index = zeros(nRows,1);
    native_time_index = zeros(nRows,1);
    initial_condition = zeros(nRows,1);
    intended_seed = nan(nRows,1);
    experiment_date = strings(nRows,1);
    well = strings(nRows,1);
    time_hours = zeros(nRows,1);
    cell_count = zeros(nRows,1);
    is_zero = false(nRows,1);
    log_floor_applied = false(nRows,1);
    cell_count_for_log = zeros(nRows,1);
    log_cell_count = zeros(nRows,1);
    log_normalized_count = zeros(nRows,1);
    ever_zero_well = false(nRows,1);
    source_dieoff_flag = false(nRows,1);

    row = 0;
    for i = 1:nTraj
        z = traj(i);
        t = double(z.time(:));
        x = double(z.cellnum(:));
        m = numel(t);
        idx = row + (1:m);
        N0v = double(z.N0);
        floored = max(x, logFloor);
        everZero = any(x == 0);
        sourceDieoff = ~isempty(z.dieoff) && any(double(z.dieoff(:)) == 1);

        trajectory_id(idx) = z.trajectory_id;
        source_index(idx) = z.source_index;
        native_time_index(idx) = (1:m).';
        initial_condition(idx) = N0v;
        if isnumeric(z.Nseed) && ~isempty(z.Nseed) && isfinite(z.Nseed(1))
            intended_seed(idx) = double(z.Nseed(1));
        end
        experiment_date(idx) = string(z.date);
        well(idx) = string(z.well);
        time_hours(idx) = t;
        cell_count(idx) = x;
        is_zero(idx) = (x == 0);
        log_floor_applied(idx) = (x < logFloor);
        cell_count_for_log(idx) = floored;
        log_cell_count(idx) = log(floored);
        log_normalized_count(idx) = log(floored ./ N0v);
        ever_zero_well(idx) = everZero;
        source_dieoff_flag(idx) = sourceDieoff;
        row = row + m;
    end

    tbl = table(trajectory_id, source_index, native_time_index, ...
        initial_condition, intended_seed, experiment_date, well, time_hours, ...
        cell_count, is_zero, log_floor_applied, cell_count_for_log, ...
        log_cell_count, log_normalized_count, ever_zero_well, ...
        source_dieoff_flag);
    tbl = sortrows(tbl, {'trajectory_id','time_hours'});

    fprintf('[makeTrajectoryTable] %d wells -> %d native observation rows\n', ...
        nTraj, height(tbl));
    fprintf('  raw zeros retained=%d | logarithm floor applied=%d\n', ...
        sum(tbl.is_zero), sum(tbl.log_floor_applied));
end
