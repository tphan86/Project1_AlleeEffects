function [momentData,audit] = buildGroupedMomentData(inputData,options)
%BUILDGROUPEDMOMENTDATA Audit mean/variance summaries by N0 and time.
%
%   [MOMENTDATA,AUDIT] = BUILDGROUPEDMOMENTDATA(INPUTDATA,OPTIONS)
%
% INPUTDATA may be the loaded processed-data structure, its RAW field, or
% the RAW.TRAJ structure array. Zero-valued observations are retained.
% Sampling variances use plug-in finite-sample formulas:
%   Var(mean) = s^2/n,
%   Var(s^2)  = [m4 - ((n-3)/(n-1))*s^4]/n,
% where s^2 is the unbiased sample variance and m4 is the empirical fourth
% central moment with divisor n. Floors are numerical safeguards only and
% are recorded. Time zero is audited but excluded from the likelihood
% because its deterministic mean/variance contain no fitted information.

    if nargin<2 || isempty(options), options=struct(); end
    options=defaults(options);
    traj=resolveTrajectories(inputData);
    n0List=double(options.initial_conditions(:));
    selected=ismember(double([traj.N0]).',n0List);
    traj=traj(selected);
    assert(numel(traj)==114, ...
        'buildGroupedMomentData:wellAudit','Expected 114 subset wells.');

    maxTime=0;
    for q=1:numel(traj)
        time=double(traj(q).time(:));
        time=time(isfinite(time));
        if ~isempty(time), maxTime=max(maxTime,max(time)); end
    end
    grid=(0:options.grid_step_hours: ...
        floor(maxTime/options.grid_step_hours)*options.grid_step_hours).';
    nRows=numel(n0List)*numel(grid);
    N0=zeros(nRows,1); time_hours=zeros(nRows,1);
    n_wells=zeros(nRows,1); observed_mean=nan(nRows,1);
    observed_variance=nan(nRows,1); fourth_central_moment=nan(nRows,1);
    n_zero_observations=zeros(nRows,1);
    sampling_variance_mean_raw=nan(nRows,1);
    sampling_variance_variance_raw=nan(nRows,1);

    row=0;
    for g=1:numel(n0List)
        group=traj(double([traj.N0])==n0List(g));
        assert(~isempty(group));
        for k=1:numel(grid)
            row=row+1; N0(row)=n0List(g); time_hours(row)=grid(k);
            values=nan(numel(group),1);
            for w=1:numel(group)
                time=double(group(w).time(:));
                count=double(group(w).cellnum(:));
                valid=isfinite(time) & isfinite(count);
                index=find(valid & abs(time-grid(k))<= ...
                    options.time_tolerance,1,'first');
                if ~isempty(index), values(w)=count(index); end
            end
            values=values(isfinite(values));
            n=numel(values); n_wells(row)=n;
            n_zero_observations(row)=nnz(values==0);
            if n==0, continue; end
            mu=mean(values); observed_mean(row)=mu;
            if n>1
                s2=var(values,0); observed_variance(row)=s2;
                m4=mean((values-mu).^4); fourth_central_moment(row)=m4;
                sampling_variance_mean_raw(row)=s2/n;
                sampling_variance_variance_raw(row)=max(0, ...
                    (m4-((n-3)/(n-1))*s2^2)/n);
            end
        end
    end

    meanFloor=resolveFloor(sampling_variance_mean_raw, ...
        options.mean_sampling_variance_floor,options.relative_floor);
    varianceFloor=resolveFloor(sampling_variance_variance_raw, ...
        options.variance_sampling_variance_floor,options.relative_floor);
    sampling_variance_mean=max(sampling_variance_mean_raw,meanFloor);
    sampling_variance_variance=max( ...
        sampling_variance_variance_raw,varianceFloor);
    mean_uncertainty_floored=isfinite(sampling_variance_mean_raw) & ...
        sampling_variance_mean_raw<meanFloor;
    variance_uncertainty_floored= ...
        isfinite(sampling_variance_variance_raw) & ...
        sampling_variance_variance_raw<varianceFloor;
    se_observed_mean=sqrt(sampling_variance_mean);
    se_observed_variance=sqrt(sampling_variance_variance);
    likelihood_eligible=time_hours>0 & n_wells>=options.min_wells & ...
        isfinite(observed_mean) & isfinite(observed_variance) & ...
        isfinite(sampling_variance_mean) & ...
        isfinite(sampling_variance_variance);
    group_id="N0="+string(N0);

    momentData=table(group_id,N0,time_hours,n_wells, ...
        n_zero_observations,observed_mean,observed_variance, ...
        fourth_central_moment,sampling_variance_mean_raw, ...
        sampling_variance_variance_raw,sampling_variance_mean, ...
        sampling_variance_variance,se_observed_mean, ...
        se_observed_variance,mean_uncertainty_floored, ...
        variance_uncertainty_floored,likelihood_eligible);

    group_N0=n0List; wells=zeros(3,1); rows=zeros(3,1);
    eligible_rows=zeros(3,1); time_min=nan(3,1); time_max=nan(3,1);
    min_contributing_wells=zeros(3,1); max_contributing_wells=zeros(3,1);
    zero_observations=zeros(3,1);
    for g=1:3
        wellMask=double([traj.N0]).'==n0List(g);
        tableMask=N0==n0List(g) & n_wells>0;
        eligible=tableMask & likelihood_eligible;
        wells(g)=nnz(wellMask); rows(g)=nnz(tableMask);
        eligible_rows(g)=nnz(eligible);
        if any(tableMask)
            time_min(g)=min(time_hours(tableMask));
            time_max(g)=max(time_hours(tableMask));
            min_contributing_wells(g)=min(n_wells(tableMask));
            max_contributing_wells(g)=max(n_wells(tableMask));
            zero_observations(g)=sum(n_zero_observations(tableMask));
        end
    end
    audit=struct();
    audit.by_initial_condition=table(group_N0,wells,rows,eligible_rows, ...
        time_min,time_max,min_contributing_wells,max_contributing_wells, ...
        zero_observations);
    audit.n_wells=numel(traj);
    audit.n_rows=height(momentData);
    audit.n_observed_rows=nnz(n_wells>0);
    audit.n_likelihood_rows=nnz(likelihood_eligible);
    audit.n_gaussian_components=2*audit.n_likelihood_rows;
    audit.mean_sampling_variance_floor=meanFloor;
    audit.variance_sampling_variance_floor=varianceFloor;
    audit.sampling_variance_method= ...
        "finite-sample plug-in using s2/n and fourth central moment";
    audit.zero_policy="include all zero-valued well observations";
    audit.time_zero_policy= ...
        "retain in audit; exclude from likelihood as deterministic initial state";
    audit.options=options;
end

function options=defaults(options)
    defaults=struct('initial_conditions',[2 4 10], ...
        'grid_step_hours',4,'time_tolerance',1e-8,'min_wells',4, ...
        'mean_sampling_variance_floor',NaN, ...
        'variance_sampling_variance_floor',NaN, ...
        'relative_floor',1e-8);
    names=fieldnames(defaults);
    for q=1:numel(names)
        if ~isfield(options,names{q}), options.(names{q})=defaults.(names{q}); end
    end
    assert(isequal(double(options.initial_conditions(:).'),[2 4 10]));
end

function traj=resolveTrajectories(inputData)
    if isstruct(inputData) && isscalar(inputData) && isfield(inputData,'raw')
        traj=inputData.raw.traj;
    elseif isstruct(inputData) && isscalar(inputData) && isfield(inputData,'traj')
        traj=inputData.traj;
    elseif isstruct(inputData) && ~isscalar(inputData) && ...
            isfield(inputData,'time') && isfield(inputData,'cellnum')
        traj=inputData;
    else
        error('buildGroupedMomentData:input', ...
            'INPUTDATA must contain RAW.TRAJ or be the trajectory array.');
    end
end

function floorValue=resolveFloor(raw,userValue,relative)
    if isfinite(userValue) && userValue>0
        floorValue=userValue;
        return
    end
    positive=raw(isfinite(raw) & raw>0);
    if isempty(positive)
        scale=1;
    else
        scale=median(positive);
    end
    floorValue=max(1e-12,relative*max(scale,1));
end
