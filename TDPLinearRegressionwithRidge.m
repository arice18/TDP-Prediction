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

%% Ridge (L2) Regularization
%Prepare training predictors and response in table form to match fitrlinear input
Xtrain = Train(:, predictors);
Ytrain = Train.(response);
%Need to standarize our data
XtrainMat = Xtrain{:,:};
XtestMat = Test{:, predictors};

mu = mean(XtrainMat, 1);
sg = std(XtrainMat, 0, 1);
%to prevent divide by 0
sg(sg==0) = 1;

XtrainZ = (XtrainMat - mu)./sg;
XtestZ = (XtestMat - mu)./sg;

%Define a grid of 80 lambda values to search over from 10^-5 to 10^1
lambda_grid = logspace(-5, 1, 80);

%Perform 5-fold CV linear regression with ridge penalty
%We're going to use fitrlinear instead of fitlm because it gives us the
%option to train with regularization
cvR = fitrlinear(XtrainZ, Ytrain,'Learner','leastsquares','Regularization','ridge', 'Lambda', lambda_grid, 'KFold', 5);

%CV loss per lambda and selection of best lambda
cvLoss = kfoldLoss(cvR, 'Mode','individual');
[~, bestIdx] = min(cvLoss);
bestLambda = lambda_grid(bestIdx);

%CV Error vs Regularization Strength
%This plot shows the mean cross-validation MSE for each regularization
%parameter λ tested during ridge regression. The red marker highlights 
% the λ that achieved the lowest average CV error.
figure;
semilogx(lambda_grid, cvLoss, 'b-', 'LineWidth', 2);
hold on;
%highlight best lambda
plot(bestLambda, cvLoss(bestIdx), 'ro', 'MarkerSize', 10, 'LineWidth', 2);

grid on;
xlabel('\lambda (Regularization Strength)', 'FontSize', 12);
ylabel('Cross-Validation MSE', 'FontSize', 12);
title('Ridge Regression Cross-Validation Curve', 'FontSize', 13, 'FontWeight', 'bold');
legend({'CV MSE','Best \lambda'}, 'Location', 'northwest');
hold off;


%Refit the final ridge model on the full training data using best lambda
mdl_ridge = fitrlinear(XtrainZ, Ytrain,'Learner','leastsquares','Regularization','ridge', 'Lambda', bestLambda);

%Evaluate the ridge model on test set that was unused 
y_true = Test.(response);
y_pred_ridge = predict(mdl_ridge, XtestZ);
rmse_ridge = sqrt(mean((y_true - y_pred_ridge).^2));
R2_ridge = 1 - sum((y_true - y_pred_ridge).^2) / sum((y_true - mean(y_true)).^2);

%Plot predicted vs actual TDP for the ridge model
figure;
scatter(y_true, y_pred_ridge, 40, 'filled'); grid on;
xlabel('Actual TDP (W)');
ylabel('Predicted TDP (W)');
title(sprintf('Predicted vs Actual TDP with L2 Regularization'));
lsline;

%Display ridge coefficients (betas) and intercept in a table
coefTbl = table(string(predictors(:)), mdl_ridge.Beta,'VariableNames', {'Predictor','Beta'});
coefTbl = [coefTbl; {"(Intercept)", mdl_ridge.Bias}];
disp('Ridge Coefficients');
disp(coefTbl);

%Save the trained ridge model and data
save('tdp_ridge_model.mat', 'mdl_ridge', 'predictors', 'bestLambda');
fprintf('Saved trained model -> tdp_ridge_model.mat\n');
