function groups = splitByInitialCondition(data, N0_list)
%SPLITBYINITIALCONDITION Split a raw struct or tidy table by N0.
%
% groups = splitByInitialCondition(raw) returns one group per N0 from the
% output of loadBT474Data. The .data field contains a trajectory struct array.
%
% groups = splitByInitialCondition(tbl) returns table subsets in .data.

    if istable(data)
        assert(ismember('initial_condition', data.Properties.VariableNames), ...
            'splitByInitialCondition:missingColumn', ...
            'Table must contain initial_condition.');
        available = unique(double(data.initial_condition)).';
        getMask = @(n0) double(data.initial_condition) == n0;
        isTableInput = true;
    elseif isstruct(data) && isfield(data, 'traj')
        available = unique(arrayfun(@(z) double(z.N0), data.traj));
        isTableInput = false;
    else
        error('splitByInitialCondition:badInput', ...
            'Input must be a trajectory table or loadBT474Data output.');
    end

    if nargin < 2 || isempty(N0_list)
        N0_list = available;
    else
        N0_list = unique(double(N0_list(:).'));
        missing = setdiff(N0_list, available);
        assert(isempty(missing), 'splitByInitialCondition:missingN0', ...
            'Requested N0 values not present: %s', mat2str(missing));
    end

    groups = repmat(struct('N0',[],'n_trajectories',[], ...
        'trajectory_ids',[],'data',[]), 1, numel(N0_list));
    for g = 1:numel(N0_list)
        N0v = N0_list(g);
        groups(g).N0 = N0v;
        if isTableInput
            subset = data(getMask(N0v),:);
            ids = unique(double(subset.trajectory_id)).';
            groups(g).data = subset;
        else
            mask = arrayfun(@(z) double(z.N0) == N0v, data.traj);
            subset = data.traj(mask);
            ids = arrayfun(@(z) double(z.trajectory_id), subset);
            groups(g).data = subset;
        end
        groups(g).trajectory_ids = ids;
        groups(g).n_trajectories = numel(ids);
    end
end
