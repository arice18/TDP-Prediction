%Linear Regression Model to predict TDP

clear; clc;

%Load dataset
dataset = 'tpu_cpus.csv';
T = readtable(dataset, 'TextType','string');
T.Properties.VariableNames = matlab.lang.makeValidName(T.Properties.VariableNames); %converts csv file name to valid matlab names


%% Data Augmentation Section
%Cores is given as like 16/32 where the first number is cores and the
%second number is threads, we only want cores
C = string(T.Cores);
Cores = nan(size(C));
for i = 1:numel(C)
    tokens = regexp(C(i), '(\d+)', 'match');%use MATLABs regex function to extract the core values from the colum
    if ~isempty(tokens)
        Cores(i) = str2double(tokens{1});%use the first number (physical cores)
    end
end
T.Cores = Cores;

%Convert clock speed strings to numeric ghz values
C = string(T.Clock);
Clock_GHz = nan(size(C));
for i = 1:numel(C)
    si = lower(C(i));
    tokens = regexp(si, '(\d+(\.\d+)?)', 'match');
    if isempty(tokens), continue; end
    vals = str2double(tokens);
    if contains(si, 'mhz')
        vals = vals / 1000; %convert mHz to ghz
    end
    if numel(vals) >= 2 && (contains(si, 'to') || contains(si, '–') || contains(si, '-') || contains(si,'—'))
        Clock_GHz(i) = mean(vals(1:2));%some values given as a range, take the average
    else
        Clock_GHz(i) = vals(1);
    end
end
T.Clock_GHz = Clock_GHz;

%Clean up nodes to only keep numerical values
P = string(T.Process);
Process_nm = nan(size(P));
for i = 1:numel(P)
    m = regexp(P(i), '(\d+(\.\d+)?)', 'tokens', 'once');
    if ~isempty(m), Process_nm(i) = str2double(m{1}); end
end
T.Process_nm = Process_nm;

%Clean up l3 cache size to only keep numerical values
L3 = string(T.L3_Cache);
L3_MB = nan(size(L3));
for i = 1:numel(L3)
    m = regexp(L3(i), '(\d+(\.\d+)?)', 'tokens', 'once');
    if ~isempty(m), L3_MB(i) = str2double(m{1}); end
end
T.L3_MB = L3_MB;

%Clean up TDP
TW = string(T.TDP);
TDP_W = nan(size(TW));
for i = 1:numel(TW)
    m = regexp(TW(i), '(\d+(\.\d+)?)', 'tokens', 'once');
    if ~isempty(m), TDP_W(i) = str2double(m{1}); end
end
T.TDP_W = TDP_W;

%Clean up release date, only want year
R = string(T.Release);
Release_dt = NaT(size(R));
R_clean = regexprep(R, '(\d+)(st|nd|rd|th)', '$1', 'ignorecase');
fmts = ["MMM dd, yyyy","MMMM dd, yyyy","dd MMM yyyy","yyyy-MM-dd", ...
        "MMM yyyy","MMMM yyyy","dd-MMM-yyyy","MMM dd yyyy"];
for i = 1:numel(R_clean)
    si = R_clean(i);
    di = NaT;
    for f = fmts
        try
            di_try = datetime(si, 'InputFormat', f, 'Locale','en_US');
            if ~isnat(di_try)
                di = di_try; break;
            end
        catch
        end
    end
    if isnat(di)
        try
            di = datetime(si, 'Locale','en_US');
        catch
        end
    end
    Release_dt(i) = di;
end
T.Release_dt  = Release_dt;
T.ReleaseYear = year(Release_dt);

%% 
% Remove incomplete rows
predictors = {'Cores','Clock_GHz','Process_nm','L3_MB','ReleaseYear'};
response   = 'TDP_W';
T = T(all(~ismissing(T(:, [predictors {response}])),2), :);

% Split data into training and testing sets (80/20)
rng(17);
cv = cvpartition(height(T), 'HoldOut', 0.2);
Train = T(training(cv), :);
Test = T(test(cv), :);

%Train linear regression model using matlab function
mdl = fitlm(Train, sprintf('%s ~ %s', response, strjoin(predictors,' + ')));

%Evaluate model on test set
y_true = Test.(response);
y_pred = predict(mdl, Test);
rmse = sqrt(mean((y_true - y_pred).^2));
R2 = 1 - sum((y_true - y_pred).^2) / sum((y_true - mean(y_true)).^2);

%print our results for rmse and r^2
fprintf('RMSE = %.2f W\nR^2  = %.3f\n\n', rmse, R2);

%Plot predicted vs actual TDP
figure;
scatter(y_true, y_pred, 40, 'filled'); grid on;
xlabel('Actual TDP (W)');
ylabel('Predicted TDP (W)');
title('Predicted vs Actual TDP (Linear Regression)');
lsline;

%Display model summary and coefficients
%disp('--- Linear Model Summary ---');
disp(mdl);

%Save trained model
save('tdp_linear_model.mat', 'mdl', 'predictors');
fprintf('Saved trained model -> tdp_linear_model.mat\n');


%% Tree Ensemble Regression(Random Forest)

%Extract matrices for training and testing
Xtrain = Train{:, predictors};
Ytrain = Train.(response);
Xtest = Test{:, predictors};
Ytest = Test.(response);

%Train a bagged ensemble of decision trees (Random Forest)
%using fitrensemble. Its fitting 200 descision trees then average their
%predictions for the final prediction. Each tree being trained on a
%different random subset of the training data. Some CPUs multiple times,
%some zero times
mdl_rf = fitrensemble(Xtrain, Ytrain, 'Method','Bag', 'NumLearningCycles', 200, 'Learners','tree');

%Evaluate the tree ensemble on the held-out test set
y_pred_rf = predict(mdl_rf, Xtest);
rmse_rf = sqrt(mean((Ytest - y_pred_rf).^2));
R2_rf = 1 - sum((Ytest - y_pred_rf).^2)/sum((Ytest - mean(Ytest)).^2);

fprintf('Random Forest: RMSE = %.2f W\nR^2  = %.3f\n\n', rmse_rf, R2_rf);

%Plot predicted vs actual TDP for the tree ensemble
figure;
scatter(Ytest, y_pred_rf, 40, 'filled'); grid on;
xlabel('Actual TDP (W)');
ylabel('Predicted TDP (W)');
title('Predicted vs Actual TDP (Random Forest Tree Ensemble)');
lsline;

% Save the trained tree ensemble model
save('tdp_tree_ensemble_model.mat', 'mdl_rf', 'predictors');
fprintf('Saved trained model -> tdp_tree_ensemble_model.mat\n');
