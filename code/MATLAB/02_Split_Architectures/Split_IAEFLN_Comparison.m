%% ========================================================================
%  Proposed Split-IAEFLN vs standard IAEFLN
%  Nonlinear system identification
%
%  IMPORTANT:
%  - Standard IAEFLN: one independent decay factor for every nonlinear
%    exponential-trigonometric feature.
%  - Proposed Split-IAEFLN: split each delayed input tap into x>0 and x<=0
%    branches. Each branch has its own weights AND its own decay factor for
%    every nonlinear feature.
%  - This is a proposed hybrid architecture, not an algorithm named in the
%    original IAEFLN paper.
%
%  The code compares both algorithms using the SAME input and desired signal.
%  Case 1: paper's time-varying nonlinearity (three parts), LMS updates.
%  Case 2: paper's nonlinear system with memory, NLMS updates.
%
%  Based on:
%  S. S. Bhattacharjee and N. V. George, IEEE TCAS-II, 2020,
%  "Nonlinear System Identification Using Exact and Approximate Improved
%  Adaptive Exponential Functional Link Networks."
%% ========================================================================
clc; clear; close all;

%% --------------------------- Choose experiment -------------------------
case_no = 2;                  % 1 = three changing nonlinearities; 2 = memory
no_of_trials = 10;            % paper: 200 for Case 1, 50 for Case 2
snr_dB = 30;

% Fast simulation lengths. Increase to paper lengths for closer reproduction.
if case_no == 1
    N = 10;
    B = 2;
    seg_len = 2e5;             % paper: 6e6 samples per part
    n_total = 3*seg_len;
    use_nlms = false;          % paper Case 1: LMS
    mu_w = 0.01;
    mu_a = 0.001;
    smooth_len = 500;
elseif case_no == 2
    N = 10;
    B = 1;
    n_total = 1e6;
    use_nlms = true;           % paper Case 2: NLMS
    mu_w = 8e-4;
    mu_a = 5e-4;
    smooth_len = 200;
else
    error('case_no must be 1 or 2.');
end

% IAEFLN/IAENLMS regularisation values.
eta_w = 1e-3;
eta_a = 1e-3;
a_init = 0;                  % zero initialization used in paper's comparisons

%% ---------------------- Dimensions and storage -------------------------
M_f = 2*B*N;                  % nonlinear features per full input buffer
M_std = 1 + N + M_f;          % standard IAEFLN weights (bias + linear + NL)
M_branch = N + M_f;           % weights in each split branch (linear + NL)

% MSE accumulation across trials (only two algorithms).
mse_acc = zeros(2, n_total);

% Save a few individual decay-factor trajectories for the last trial.
selected = unique([1, min(2,M_f), min(3,M_f), min(B*N+1,M_f), M_f]);
hist_step = 100;
n_hist = floor(n_total/hist_step);
a_std_hist = zeros(numel(selected), n_hist);
a_pos_hist = zeros(numel(selected), n_hist);
a_neg_hist = zeros(numel(selected), n_hist);

fprintf('Case %d | N=%d | B=%d | samples=%d | trials=%d\n', ...
        case_no, N, B, n_total, no_of_trials);

%% ------------------------------ Trials ---------------------------------
for itr = 1:no_of_trials
    fprintf('Trial %d of %d\n', itr, no_of_trials);
    rng(itr);

    %% Input and unknown nonlinear system
    x = rand(1, n_total) - 0.5;        % uniform in [-0.5, 0.5]
    p = zeros(1, n_total);

    if case_no == 1
        % Part A: asymmetric loudspeaker nonlinearity (paper Eq. 26)
        iA = 1:seg_len;
        xa = x(iA);
        rA = 1.5*xa - 0.3*xa.^2;
        theta = 0.5*ones(size(rA));
        theta(rA > 0) = 4;
        p(iA) = 2*(1./(1 + exp(-theta.*rA)) - 0.5);

        % Part B: symmetric soft clipping (paper Eq. 27), upsilon = 0.1
        iB = seg_len+1:2*seg_len;
        xb = x(iB);
        ab = abs(xb);
        pb = sign(xb);
        v = 0.1;
        k1 = ab <= v;
        k2 = ab > v & ab <= 2*v;
        pb(k1) = (2/(3*v))*xb(k1);
        pb(k2) = sign(xb(k2)).*(3 - (2 - ab(k2)/v).^2)/3;
        p(iB) = pb;

        % Part C: exponential-trigonometric nonlinearity (paper Eq. 28)
        iC = 2*seg_len+1:3*seg_len;
        xc = x(iC);
        p(iC) = exp(xc/2).*(sin(pi*xc) + ...
                    0.3*sin(3*pi*xc) + 0.1*sin(5*pi*xc));
    else
        % Case II: nonlinear system with memory (paper Eq. 29), x(n-4)
        x4 = [zeros(1,4), x(1:end-4)];
        p = 0.6*sin(pi*x).^3 - 2./(x.^3 + 2) ...
            - 0.1*cos(4*pi*x4) + 1.125;
    end

    % Generate one common noise realization for both algorithms.
    noise_power = mean(p.^2)/(10^(snr_dB/10));
    noise = sqrt(noise_power)*randn(1, n_total);
    d = p + noise;

    %% ---------------- Standard IAEFLN initialization -------------------
    buf_std = zeros(1,N);
    w_std = zeros(1,M_std);
    a_std = a_init*ones(1,M_f);

    %% --------------- Proposed Split-IAEFLN initialization ---------------
    buf_split = zeros(1,N);
    b_split = 0;                         % one shared bias
    w_pos = zeros(1,M_branch);           % positive branch weights
    w_neg = zeros(1,M_branch);           % negative branch weights
    a_pos = a_init*ones(1,M_f);          % individual positive decay factors
    a_neg = a_init*ones(1,M_f);          % individual negative decay factors

    e_std_sq = zeros(1,n_total);
    e_split_sq = zeros(1,n_total);
    hist_count = 0;

    %% -------------------------- Sample loop -----------------------------
    for n = 1:n_total
        % Current and delayed input samples; newest sample is first.
        buf_std = [x(n), buf_std(1:end-1)];
        buf_split = [x(n), buf_split(1:end-1)];

        % Common trig basis: all sine harmonics, then all cosine harmonics.
        Bv = (1:B)';
        Arg = pi*Bv*buf_std;                    % B x N
        trig = [reshape(sin(Arg),1,[]), ...
                reshape(cos(Arg),1,[])];       % 1 x (2BN)
        absrep = [reshape(repmat(abs(buf_std),B,1),1,[]), ...
                  reshape(repmat(abs(buf_std),B,1),1,[])];
        lin = [1, buf_std];

        %% ====================== Standard IAEFLN =========================
        f_std = exp(-a_std.*absrep).*trig;
        g_std = [lin, f_std];
        y_std = w_std*g_std.';
        e_std = d(n)-y_std;

        % Eq. (14) vector gradient term: one rho_j for every a_j.
        rho_std = -absrep.*f_std.*w_std(N+2:end);

        if use_nlms
            w_std = w_std + mu_w*e_std*g_std/(g_std*g_std.' + eta_w);
            a_std = a_std + (mu_a*e_std*rho_std)./(rho_std.^2 + eta_a);
        else
            w_std = w_std + mu_w*e_std*g_std;
            a_std = a_std + mu_a*e_std*rho_std;
        end
        e_std_sq(n) = e_std^2;

        %% ====================== Proposed Split-IAEFLN ===================
        % Sign masks are applied per tap. x=0 belongs to negative branch.
        m_pos = double(buf_split > 0);
        m_neg = double(buf_split <= 0);

        % Repeat each tap mask across all harmonics and both sin/cos groups.
        mask_pos_rep = [reshape(repmat(m_pos,B,1),1,[]), ...
                        reshape(repmat(m_pos,B,1),1,[])];
        mask_neg_rep = [reshape(repmat(m_neg,B,1),1,[]), ...
                        reshape(repmat(m_neg,B,1),1,[])];

        % Independent exponential envelopes in each sign branch.
        f_pos = exp(-a_pos.*absrep).*trig.*mask_pos_rep;
        f_neg = exp(-a_neg.*absrep).*trig.*mask_neg_rep;

        % Each branch contains its own split linear and nonlinear features.
        u_pos = [buf_split.*m_pos, f_pos];
        u_neg = [buf_split.*m_neg, f_neg];

        y_split = b_split + w_pos*u_pos.' + w_neg*u_neg.';
        e_split = d(n)-y_split;

        % Individual decay gradients. Inactive-side features have zero z/rho.
        z_pos = -absrep.*f_pos;
        z_neg = -absrep.*f_neg;
        rho_pos = w_pos(N+1:end).*z_pos;
        rho_neg = w_neg(N+1:end).*z_neg;

        if use_nlms
            % One common NLMS normalizer for [bias, positive branch, negative branch].
            norm_split = 1 + u_pos*u_pos.' + u_neg*u_neg.' + eta_w;
            b_split = b_split + mu_w*e_split/norm_split;
            w_pos = w_pos + mu_w*e_split*u_pos/norm_split;
            w_neg = w_neg + mu_w*e_split*u_neg/norm_split;

            % Componentwise normalized update for each independent decay factor.
            a_pos = a_pos + (mu_a*e_split*rho_pos)./(rho_pos.^2 + eta_a);
            a_neg = a_neg + (mu_a*e_split*rho_neg)./(rho_neg.^2 + eta_a);
        else
            % LMS updates using the common overall error.
            b_split = b_split + mu_w*e_split;
            w_pos = w_pos + mu_w*e_split*u_pos;
            w_neg = w_neg + mu_w*e_split*u_neg;
            a_pos = a_pos + mu_a*e_split*rho_pos;
            a_neg = a_neg + mu_a*e_split*rho_neg;
        end
        e_split_sq(n) = e_split^2;

        % Stop early with a useful diagnostic if either implementation diverges.
        if ~isfinite(y_std) || ~isfinite(y_split) || ...
           any(~isfinite(a_std)) || any(~isfinite(a_pos)) || any(~isfinite(a_neg))
            error(['Numerical divergence at trial %d, iteration %d. ', ...
                   'Inspect step sizes and decay-factor trajectories.'], itr, n);
        end

        % Save trajectories from the final trial only (subsampled).
        if itr == no_of_trials && mod(n,hist_step) == 0
            hist_count = hist_count + 1;
            a_std_hist(:,hist_count) = a_std(selected).';
            a_pos_hist(:,hist_count) = a_pos(selected).';
            a_neg_hist(:,hist_count) = a_neg(selected).';
        end
    end

    mse_acc(1,:) = mse_acc(1,:) + e_std_sq/no_of_trials;
    mse_acc(2,:) = mse_acc(2,:) + e_split_sq/no_of_trials;
end

%% ------------------------------ MSE plot -------------------------------
h = ones(1,smooth_len)/smooth_len;
mse_std = filter(h,1,mse_acc(1,:));
mse_split = filter(h,1,mse_acc(2,:));

figure;
plot(10*log10(max(mse_std,eps)),'LineWidth',1.2); hold on;
plot(10*log10(max(mse_split,eps)),'LineWidth',1.2);
grid on;
xlabel('Iterations'); ylabel('MSE (dB)');
legend('Standard IAEFLN','Proposed Split-IAEFLN','Location','best');
title(sprintf('IAEFLN vs Split-IAEFLN | Case %d | %d trials',case_no,no_of_trials));

%% ---------------------- Decay-factor trajectories ----------------------
it_hist = (1:hist_count)*hist_step;
figure;
subplot(3,1,1);
plot(it_hist,a_std_hist.','LineWidth',1.0); grid on;
xlabel('Iterations'); ylabel('a_j'); title('Standard IAEFLN: selected decay factors');
subplot(3,1,2);
plot(it_hist,a_pos_hist.','LineWidth',1.0); grid on;
xlabel('Iterations'); ylabel('a_{+,j}'); title('Split-IAEFLN: positive-branch decay factors');
subplot(3,1,3);
plot(it_hist,a_neg_hist.','LineWidth',1.0); grid on;
xlabel('Iterations'); ylabel('a_{-,j}'); title('Split-IAEFLN: negative-branch decay factors');

%% ---------------------------- Final results ----------------------------
last_count = min(1000,n_total);
mse_std_db = 10*log10(mean(mse_acc(1,end-last_count+1:end)));
mse_split_db = 10*log10(mean(mse_acc(2,end-last_count+1:end)));

fprintf('\nFinal average MSE over last %d samples:\n',last_count);
fprintf('Standard IAEFLN     : %.4f dB\n',mse_std_db);
fprintf('Proposed Split-IAEFLN: %.4f dB\n',mse_split_db);

fprintf('\nParameter counts:\n');
fprintf('Standard IAEFLN: %d weights + %d decay factors = %d total\n', ...
        M_std,M_f,M_std+M_f);
fprintf('Split-IAEFLN   : %d weights + %d decay factors = %d total\n', ...
        1+2*M_branch,2*M_f,1+2*M_branch+2*M_f);

fprintf('\nMean decay factors after training:\n');
fprintf('Standard IAEFLN mean a       : %.6f\n',mean(a_std));
fprintf('Split-IAEFLN mean a_pos      : %.6f\n',mean(a_pos));
fprintf('Split-IAEFLN mean a_neg      : %.6f\n',mean(a_neg));

%% ========================================================================
% Notes:
% 1. This is a proposed hybrid Split-IAEFLN, not a published algorithm
%    from the 2020 IAEFLN paper.
% 2. Both methods use the same input, desired signal, noise realization,
%    expansion order, and LMS/NLMS mode for a fair comparison.
% 3. The split model has one shared bias, separate positive/negative linear
%    weights, separate positive/negative nonlinear weights, and separate
%    individual decay-factor vectors.
% 4. No clipping or leakage is imposed on a, a_pos, or a_neg. Add such
%    constraints only as a clearly identified modification if needed.
% 5. For a closer paper reproduction, use 200 trials and 6e6 samples per
%    Case-I part, or 50 trials for Case II. These settings are expensive.
%% ========================================================================
