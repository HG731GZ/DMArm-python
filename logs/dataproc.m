clear;
[logFile, logDir] = uigetfile('teleop_*.csv', '选择遥操作日志');
if isequal(logFile, 0)
    clear logFile logDir
    return
end

% 按 CSV 表头读取，保留每一个采样点。
logPath = fullfile(logDir, logFile);
logOpts = detectImportOptions(logPath, 'Delimiter', ',', 'Encoding', 'UTF-8', ...
    'VariableNamesLine', 1, 'VariableNamingRule', 'preserve');
logOpts.DataLines = [2 Inf];
logNames = logOpts.VariableNames;

% 业务数值按 double 读取，保留原始电机码值的整数精度，缺失采样填 NaN。
isInteger = endsWith(logNames, {'_session', '_seq', '_us'});
valueNames = logNames(~isInteger);
logOpts = setvartype(logOpts, valueNames, 'double');
logOpts = setvaropts(logOpts, valueNames, 'TreatAsMissing', {'NULL', 'nan', 'NaN'}, 'FillValue', NaN);
% v5 的回显、提交和源目标身份以及四组采样时刻均按 uint64 读取。
integerNames = logNames(isInteger);
logOpts = setvartype(logOpts, integerNames, 'uint64');
logOpts = setvaropts(logOpts, integerNames, 'TreatAsMissing', 'NULL', 'FillValue', uint64(0));
logOpts.MissingRule = 'fill';
logTable = readtable(logPath, logOpts);

for logIndex = 1:numel(logNames)
    logName = logNames{logIndex};
    logParts = regexp(logName, '^(master|slave)_j([1-6])_(.+)$', 'tokens', 'once');

    if isempty(logParts)
        % 非六轴字段直接使用原名，包括 master_gripper_motor_*_code。
        assignin('base', logName, logTable.(logName));

    elseif strcmp(logParts{2}, '1')
        % 遇到 J1 时，一次取出同一字段的 J1～J6，按轴号排成六列。
        % 参考与源目标分别导入 q_ref/dq_ref 和 q_source/dq_source 对应的六轴数组。
        % 三类力矩分别导入 slave_command_torque_nm、slave_measured_torque_nm 和 slave_raw_torque_nm。
        % 原始反馈码按此规则导入为 master_motor_position_code、master_motor_velocity_code 和 master_motor_torque_code。
        logGroup = [logParts{1} '_' logParts{3}];
        logColumns = cell(1, 6);
        for logAxis = 1:6
            logColumns{logAxis} = sprintf('%s_j%d_%s', ...
                logParts{1}, logAxis, logParts{3});
        end
        assignin('base', logGroup, logTable{:, logColumns});
    end
end

clear logFile logDir logPath logOpts logNames logTable isInteger valueNames integerNames
clear logIndex logName logParts logGroup logColumns logAxis

%%

master_slave_qd=master_q_rad-slave_q_rad;
master_slave_dqd=master_filtered_velocity_error_rad_s;
k=[40,40,40,20,20,20];
b=[10, 10, 10, 5, 5, 5]*0.5;
t_damp=master_slave_dqd.*b;
t_stif=master_slave_qd.*k;

figure(1);clf(1);
plot(clip(t_stif(:,3),-5,5));
hold on;
plot(clip(clip(t_stif(:,3),-5,5)-clip(t_damp(:,3),-5,5),-5,5));
legend([{'no damping'},{'damping'}]);

