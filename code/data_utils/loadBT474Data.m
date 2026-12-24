function raw = loadBT474Data(matPath, N0_list)
%LOADBT474DATA Load and filter the full BT-474 trajectory dataset.
%
% raw = loadBT474Data() locates data/raw/BT474_dataset.mat in the repository (or ../Raw_Dataset/BT474_dataset.mat in the original layout) from the
% Phase 2 directory and keeps every record with a finite positive integer N0
% and badfit ~= 1.
%
% raw = loadBT474Data(matPath, N0_list) optionally selects any requested N0
% values. An empty N0_list means all valid initial conditions.
%
% The source MAT file is read-only. The returned trajectories are copies with
% stable trajectory_id and source_index fields added for provenance.

    if nargin < 1 || isempty(matPath)
        thisDir = fileparts(mfilename('fullpath'));
        repoRoot = fullfile(thisDir, '..', '..');
        matPath = fullfile(repoRoot, 'data', 'raw', 'BT474_dataset.mat');
        if ~isfile(matPath)   % original project layout
            matPath = fullfile(repoRoot, '..', 'Raw_Dataset', 'BT474_dataset.mat');
        end
    end
    selectAll = (nargin < 2 || isempty(N0_list));

    assert(isfile(matPath), 'loadBT474Data:fileNotFound', ...
        'BT-474 source MAT file not found: %s', matPath);

    info = dir(matPath);
    S = load(matPath);
    variables = fieldnames(S);
    assert(isfield(S, 'BT') && isstruct(S.BT), ...
        'loadBT474Data:missingBT', ...
        'Expected a struct array named BT in %s.', matPath);

    BT = S.BT(:).';
    nRecords = numel(BT);
    required = {'time','cellnum','N0','Nseed','date','well', ...
        'badfit','dieoff','tdieoff','persist','color'};
    missingFields = setdiff(required, fieldnames(BT));
    assert(isempty(missingFields), 'loadBT474Data:missingFields', ...
        'BT is missing required fields: %s', strjoin(missingFields, ', '));

    observedN0 = nan(nRecords, 1);
    validN0 = false(nRecords, 1);
    badfitFlag = false(nRecords, 1);
    for i = 1:nRecords
        value = BT(i).N0;
        if isnumeric(value) && isscalar(value) && isfinite(value) && ...
                value >= 1 && value == round(value)
            observedN0(i) = double(value);
            validN0(i) = true;
        end
        flag = BT(i).badfit;
        if ~isempty(flag) && isnumeric(flag)
            badfitFlag(i) = any(double(flag(:)) == 1);
        end
    end

    baseKeep = validN0 & ~badfitFlag;
    if selectAll
        N0_list = unique(observedN0(baseKeep)).';
    else
        validateattributes(N0_list, {'numeric'}, ...
            {'vector','integer','positive','finite'}, mfilename, 'N0_list');
        N0_list = unique(double(N0_list(:).'));
    end
    keep = baseKeep & ismember(observedN0, N0_list);

    sourceIndices = find(keep);
    traj = BT(keep);
    for i = 1:numel(traj)
        traj(i).trajectory_id = i;
        traj(i).source_index = sourceIndices(i);
    end

    excluded = ~keep;
    exclusionReason = strings(sum(excluded), 1);
    excludedIndex = find(excluded);
    for j = 1:numel(excludedIndex)
        i = excludedIndex(j);
        if ~validN0(i)
            exclusionReason(j) = "invalid_N0";
        elseif badfitFlag(i)
            exclusionReason(j) = "badfit_equals_1";
        else
            exclusionReason(j) = "N0_not_requested";
        end
    end
    exclusions = table(excludedIndex, observedN0(excluded), ...
        badfitFlag(excluded), exclusionReason, ...
        'VariableNames', {'source_index','observed_N0','badfit_flag','reason'});

    countN0 = N0_list(:);
    nWells = zeros(numel(countN0), 1);
    for j = 1:numel(countN0)
        nWells(j) = sum(observedN0(keep) == countN0(j));
    end
    countsByN0 = table(countN0, nWells, ...
        'VariableNames', {'initial_condition','n_wells'});

    raw = struct();
    raw.traj = traj;
    raw.N0_list = N0_list;
    raw.counts_by_N0 = countsByN0;
    raw.exclusions = exclusions;
    raw.source_file = char(java.io.File(matPath).getCanonicalPath());
    raw.source_bytes = info.bytes;
    raw.source_modified = info.date;
    raw.all_variables = variables;
    raw.n_total_records = nRecords;
    raw.n_valid_N0 = sum(validN0);
    raw.n_badfit_equals_1 = sum(badfitFlag);
    raw.n_usable_before_N0_selection = sum(baseKeep);
    raw.n_selected = numel(traj);
    raw.selection_is_all_valid_N0 = selectAll;

    if selectAll && nRecords == 410
        assert(raw.n_selected == 357, 'loadBT474Data:unexpectedUsableCount', ...
            'Expected 357 usable wells; found %d.', raw.n_selected);
        assert(isequal(raw.N0_list, 1:18), ...
            'loadBT474Data:unexpectedN0Range', ...
            'Expected usable N0 values 1:18; found [%s].', num2str(raw.N0_list));
    end

    fprintf('[loadBT474Data] %s\n', raw.source_file);
    fprintf('  records=%d | valid N0=%d | badfit==1=%d | selected=%d\n', ...
        nRecords, raw.n_valid_N0, raw.n_badfit_equals_1, raw.n_selected);
    fprintf('  selected N0 values: %s\n', mat2str(raw.N0_list));
end
