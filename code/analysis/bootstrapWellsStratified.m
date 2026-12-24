function [bootstrapData,audit] = bootstrapWellsStratified(data,options)
%BOOTSTRAPWELLSSTRATIFIED Resample complete wells within prespecified strata.
%
%   [BOOTSTRAPDATA,AUDIT] = BOOTSTRAPWELLSSTRATIFIED(DATA,OPTIONS)
%
% DATA is the processed BT-474 structure loaded from bt474_clean.mat and
% must contain DATA.raw.traj and DATA.transitions. Each selected source well
% is copied with all of its native observations and all of its four-hour
% transitions. Individual transitions are never sampled independently.
%
% OPTIONS fields:
%   initial_conditions  N0 values to retain (default: all in DATA.raw)
%   seed                reproducible RNG seed (default: 20260805)
%   stratify_by_date    use joint N0-by-date strata (default: false)
%   replicate_id       identifier recorded in the audit (default: 1)
%
% The returned trajectory_id is a bootstrap draw identifier. The original
% well identity is retained as bootstrap_source_trajectory_id. Duplicate
% draws of one source well therefore remain distinct bootstrap wells.

    if nargin<2 || isempty(options), options=struct(); end
    options=applyDefaults(data,options);
    validateInput(data,options);

    trajectories=data.raw.traj(:);
    sourceN0=double([trajectories.N0]).';
    keep=ismember(sourceN0,double(options.initial_conditions(:)));
    eligible=find(keep);
    n0=sourceN0(eligible);
    dates=string({trajectories(eligible).date}).';

    if options.stratify_by_date
        [group,stratumN0,stratumDate]=findgroups(n0,dates);
    else
        [group,stratumN0]=findgroups(n0);
        stratumDate=repmat("all dates pooled",numel(stratumN0),1);
    end

    rng(options.seed,'twister');
    selectedEligibleIndex=zeros(numel(eligible),1);
    outputPosition=0;
    nStrata=max(group);
    originalCount=zeros(nStrata,1);
    bootstrapCount=zeros(nStrata,1);
    uniqueSourceCount=zeros(nStrata,1);
    for s=1:nStrata
        members=find(group==s);
        count=numel(members);
        draw=members(randi(count,count,1));
        rows=outputPosition+(1:count);
        selectedEligibleIndex(rows)=draw;
        outputPosition=outputPosition+count;
        originalCount(s)=count;
        bootstrapCount(s)=count;
        uniqueSourceCount(s)=numel(unique(draw));
    end
    assert(outputPosition==numel(eligible));
    sourceTrajectoryIndex=eligible(selectedEligibleIndex);
    sourceTrajectoryID=double([trajectories(sourceTrajectoryIndex).trajectory_id]).';

    bootstrapTraj=trajectories(sourceTrajectoryIndex);
    for q=1:numel(bootstrapTraj)
        bootstrapTraj(q).bootstrap_source_trajectory_id=sourceTrajectoryID(q);
        bootstrapTraj(q).bootstrap_draw_index=q;
        bootstrapTraj(q).bootstrap_replicate_id=options.replicate_id;
        bootstrapTraj(q).trajectory_id=q;
    end

    bootstrapTransitions=resampleTransitions( ...
        data.transitions,sourceTrajectoryID);
    bootstrapRaw=data.raw;
    bootstrapRaw.traj=bootstrapTraj;
    bootstrapRaw.N0_list=unique(double([bootstrapTraj.N0]),'sorted');
    bootstrapRaw.counts_by_N0=arrayfun(@(value) ...
        nnz(double([bootstrapTraj.N0])==value),bootstrapRaw.N0_list);
    bootstrapRaw.n_selected=numel(bootstrapTraj);
    bootstrapRaw.selection_is_all_valid_N0=isequal( ...
        double(bootstrapRaw.N0_list(:).'),double(data.raw.N0_list(:).'));

    drawIndex=(1:numel(sourceTrajectoryID)).';
    bootstrapTrajectoryID=drawIndex;
    initialCondition=double([bootstrapTraj.N0]).';
    experimentDate=string({bootstrapTraj.date}).';
    drawMap=table(drawIndex,bootstrapTrajectoryID,sourceTrajectoryID, ...
        initialCondition,experimentDate, ...
        'VariableNames',{'draw_index','bootstrap_trajectory_id', ...
        'source_trajectory_id','N0','experiment_date'});

    audit=struct();
    audit.replicate_id=options.replicate_id;
    audit.seed=options.seed;
    audit.stratify_by_date=options.stratify_by_date;
    audit.initial_conditions=double(options.initial_conditions(:).');
    audit.n_source_wells=numel(eligible);
    audit.n_bootstrap_wells=numel(bootstrapTraj);
    audit.n_unique_source_wells=numel(unique(sourceTrajectoryID));
    audit.n_transitions=numel(bootstrapTransitions.x_from);
    audit.n_positive_transitions=nnz(bootstrapTransitions.x_from>0 & ...
        bootstrapTransitions.x_to>0);
    audit.n_zero_endpoints=nnz(bootstrapTransitions.x_to<=0);
    audit.strata=table(double(stratumN0(:)),string(stratumDate(:)), ...
        originalCount,bootstrapCount,uniqueSourceCount, ...
        'VariableNames',{'N0','experiment_date','original_wells', ...
        'bootstrap_wells','unique_source_wells'});
    audit.draw_map=drawMap;
    audit.whole_well_resampling_verified=verifyWholeWells( ...
        data.transitions,bootstrapTransitions,drawMap);
    assert(audit.n_source_wells==audit.n_bootstrap_wells);
    assert(all(audit.strata.original_wells==audit.strata.bootstrap_wells));
    assert(audit.whole_well_resampling_verified);

    bootstrapData=struct('raw',bootstrapRaw, ...
        'transitions',bootstrapTransitions,'draw_map',drawMap, ...
        'bootstrap_audit',audit);
end

function options=applyDefaults(data,options)
    defaults=struct('initial_conditions',double(data.raw.N0_list(:).'), ...
        'seed',20260805,'stratify_by_date',false,'replicate_id',1);
    names=fieldnames(defaults);
    for q=1:numel(names)
        if ~isfield(options,names{q}), options.(names{q})=defaults.(names{q}); end
    end
    options.initial_conditions=unique(double(options.initial_conditions(:).'), ...
        'sorted');
end

function validateInput(data,options)
    assert(isstruct(data) && isfield(data,'raw') && ...
        isfield(data.raw,'traj') && isfield(data,'transitions'));
    assert(~isempty(data.raw.traj));
    requiredTrajectory={'N0','date','trajectory_id','time','cellnum'};
    assert(all(isfield(data.raw.traj,requiredTrajectory)));
    requiredTransition={'trajectory_id','initial_condition','time_from_hours', ...
        'dt_hours','x_from','x_to'};
    assert(all(isfield(data.transitions,requiredTransition)));
    available=unique(double([data.raw.traj.N0]));
    assert(all(ismember(options.initial_conditions,available)));
    validateattributes(options.seed,{'numeric'},{'scalar','integer','nonnegative'});
    validateattributes(options.replicate_id,{'numeric'},{'scalar','integer','positive'});
end

function output=resampleTransitions(transitions,sourceIDs)
    fields=fieldnames(transitions);
    output=struct();
    sourceTransitionID=double(transitions.trajectory_id(:));
    blocks=cell(numel(sourceIDs),1);
    blockLengths=zeros(numel(sourceIDs),1);
    for q=1:numel(sourceIDs)
        blocks{q}=find(sourceTransitionID==sourceIDs(q));
        blockLengths(q)=numel(blocks{q});
    end
    total=sum(blockLengths);
    for f=1:numel(fields)
        value=transitions.(fields{f});
        if size(value,1)~=numel(sourceTransitionID)
            output.(fields{f})=value;
            continue
        end
        if iscell(value)
            combined=cell(total,size(value,2));
        elseif isstring(value)
            combined=strings(total,size(value,2));
        else
            combined=zeros([total,size(value,2)],'like',value);
        end
        position=0;
        for q=1:numel(blocks)
            rows=blocks{q}; count=numel(rows);
            target=position+(1:count);
            combined(target,:)=value(rows,:);
            if strcmp(fields{f},'trajectory_id')
                combined(target,:)=cast(q,'like',combined);
            end
            position=position+count;
        end
        output.(fields{f})=combined;
    end
end

function passed=verifyWholeWells(source,bootstrap,drawMap)
    passed=true;
    for q=1:height(drawMap)
        sourceRows=double(source.trajectory_id)==drawMap.source_trajectory_id(q);
        bootRows=double(bootstrap.trajectory_id)==drawMap.bootstrap_trajectory_id(q);
        if nnz(sourceRows)~=nnz(bootRows)
            passed=false; return
        end
        fields={'initial_condition','time_from_hours','dt_hours','x_from','x_to'};
        for f=1:numel(fields)
            a=source.(fields{f})(sourceRows,:);
            b=bootstrap.(fields{f})(bootRows,:);
            if ~isequaln(a,b), passed=false; return; end
        end
    end
end
