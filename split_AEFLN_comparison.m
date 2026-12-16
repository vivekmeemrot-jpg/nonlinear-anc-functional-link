%% ===========================================================================
%  Split IAEFLN (positive / negative input halves, one decay factor per
%  basis function in each half) compared with AEFLN, IAEFLN and Split AEFLN
%  Unknown system: sigmoid soft-clipping loudspeaker model (Case-I)
%  All updates are plain LMS (same style as the Split AEFLN LMS code)
%
%  Refs: V. Patel et al., IEEE TCAS-I, 63(9), 2016 (AEFLN)
%        S. S. Bhattacharjee, N. V. George, IEEE TCAS-II, 67(12), 2020 (IAEFLN)
%
%  Expansion for every tap x(n-k+1), order P, trig = [sin(pi l x), cos(pi l x)]:
%    AEFLN        : exp(-a      |x|) .* trig           1 decay factor
%    IAEFLN       : exp(-a_j    |x|) .* trig           2PN decay factors
%    Split AEFLN  : x>0 -> exp(-a_pos   |x|).*trig, x<=0 -> exp(-a_neg   |x|).*trig
%                                                      2 decay factors
%    Split IAEFLN : x>0 -> exp(-a_pos_j |x|).*trig, x<=0 -> exp(-a_neg_j |x|).*trig
%                                                      4PN decay factors
%    Split filters: y = w0 + w_pos*u_pos' + w_neg*u_neg', with the linear
%    taps also split (x.*m_pos, x.*m_neg).
%
%  Decay-factor updates (LMS):
%    single factor : a   <- a   + mu_a * e * sum(rho)
%    per element   : a_j <- a_j + mu_a * e * rho_j
%    rho_j = -|x_j| * f_j * w_j      (f_j = enveloped basis function)
%    split filters add a small leak: a <- (1-gamma_a)*a + ...
%% ===========================================================================
clc; clear; close all;

%% Experiment settings
no_of_independent_trials = 10;
no_of_inputs = 100000;

% Noise: 'fixed'    -> awgn(input,30): noise power 1e-3, floor -30 dB
%                      (as in your previous codes)
%        'measured' -> 30 dB below the power of the plant output
%                      (as in the IAEFLN paper), floor about -37 dB
noise_mode = 'fixed';

%% Filter size (identical for all filters)
N = 10;          % taps
P = 1;           % expansion order

%% Step sizes (LMS)
mu_weight   = 0.005;   % weights, all filters
mu_a_std    = 0.5;     % AEFLN
mu_a_i      = 0.5;     % IAEFLN (per element)
mu_a_split  = 0.1;     % Split AEFLN (a_pos, a_neg)
mu_a_si     = 0.5;     % Split IAEFLN (per element, each half)
gamma_a     = 3e-5;    % leak for both split filters

%% Lengths
M_f    = 2*P*N;            % enveloped basis functions per filter / per half
M_std  = 1 + N + M_f;      % AEFLN, IAEFLN
M_part = N + M_f;          % each split half
names  = {'AEFLN', 'IAEFLN', 'Split AEFLN', 'Split IAEFLN'};
nF     = numel(names);

%% Storage (accumulated over trials to save memory)
mse_acc   = zeros(nF, no_of_inputs);
a_std_acc = zeros(1, no_of_inputs);     % AEFLN a
a_sp_acc  = zeros(2, no_of_inputs);     % Split AEFLN a_pos, a_neg
a_i_last  = zeros(1, M_f);              % final IAEFLN a_j (mean over trials)
a_sip_last = zeros(1, M_f);             % final Split IAEFLN a_pos_j
a_sin_last = zeros(1, M_f);             % final Split IAEFLN a_neg_j
floor_acc = 0;

%% Monte Carlo simulation
for itr = 1:no_of_independent_trials

    clc;
    fprintf('Independent Trial No: %d of %d  (LMS, noise: %s)\n', ...
            itr, no_of_independent_trials, noise_mode);
    rng(itr);

    %% Input, plant output and noise (shared by all filters)
    input = rand(1, no_of_inputs) - 0.5;
    q   = 1.5*input - 0.3*input.^2;
    rho = 0.5*ones(size(q));  rho(q > 0) = 4;
    p   = 2*((1 ./ (1 + exp(-rho.*q))) - 0.5);
    switch noise_mode
        case 'fixed'
            noise = awgn(input, 30) - input;
        case 'measured'
            noise = awgn(p, 30, 'measured') - p;
    end
    desired = p + noise;
    floor_acc = floor_acc + mean(noise.^2)/no_of_independent_trials;

    %% Initialisation
    % AEFLN
    w_std = zeros(1, M_std);  a_std = 0;
    % IAEFLN
    w_i   = zeros(1, M_std);  a_i   = zeros(1, M_f);
    % Split AEFLN
    w0_s  = 0;  wp_s = zeros(1, M_part);  wn_s = zeros(1, M_part);
    ap_s  = 0;  an_s = 0;
    % Split IAEFLN
    w0_si = 0;  wp_si = zeros(1, M_part);  wn_si = zeros(1, M_part);
    ap_si = zeros(1, M_f);  an_si = zeros(1, M_f);

    input_buffer = zeros(1, N);
    e2 = zeros(nF, no_of_inputs);
    a_std_h = zeros(1, no_of_inputs);
    a_sp_h  = zeros(2, no_of_inputs);

    for i = 1:no_of_inputs

        %% Tap-delay line and common pieces
        input_buffer = [input(i) input_buffer(1:end-1)];
        X    = input_buffer;
        absX = abs(X);
        trig = zeros(1, M_f);
        for l = 1:P
            trig((l-1)*2*N + (1:N))     = sin(pi*l*X);
            trig((l-1)*2*N + N + (1:N)) = cos(pi*l*X);
        end
        absrep = repmat(absX, 1, 2*P);          % |x| for every basis function

        m_pos = double(X >  0);
        m_neg = double(X <= 0);
        mp_rep = repmat(m_pos, 1, 2*P);
        mn_rep = repmat(m_neg, 1, 2*P);
        d = desired(i);

        %% ======================= AEFLN ==============================
        f   = exp(-a_std*absrep) .* trig;
        u   = [1, X, f];
        e   = d - w_std*u';
        g   = sum(-absrep .* f .* w_std(N+2:end));   % d y / d a
        a_std = a_std + mu_a_std*e*g;
        w_std = w_std + mu_weight*e*u;
        e2(1, i) = e^2;

        %% ======================= IAEFLN =============================
        f   = exp(-a_i .* absrep) .* trig;           % own a_j per function
        u   = [1, X, f];
        e   = d - w_i*u';
        rho_i = -absrep .* f .* w_i(N+2:end);       % d y / d a_j
        a_i = a_i + mu_a_i*e*rho_i;
        w_i = w_i + mu_weight*e*u;
        e2(2, i) = e^2;

        %% ===================== Split AEFLN ==========================
        fp  = exp(-ap_s*absrep) .* trig .* mp_rep;
        fn  = exp(-an_s*absrep) .* trig .* mn_rep;
        up  = [X.*m_pos, fp];
        un  = [X.*m_neg, fn];
        e   = d - (w0_s + wp_s*up' + wn_s*un');
        gp  = sum(-absrep .* fp .* wp_s(N+1:end));
        gn  = sum(-absrep .* fn .* wn_s(N+1:end));
        ap_s = (1 - gamma_a)*ap_s + mu_a_split*e*gp;
        an_s = (1 - gamma_a)*an_s + mu_a_split*e*gn;
        w0_s = w0_s + mu_weight*e;
        wp_s = wp_s + mu_weight*e*up;
        wn_s = wn_s + mu_weight*e*un;
        e2(3, i) = e^2;

        %% ===================== Split IAEFLN =========================
        fp  = exp(-ap_si .* absrep) .* trig .* mp_rep;   % own a_pos_j
        fn  = exp(-an_si .* absrep) .* trig .* mn_rep;   % own a_neg_j
        up  = [X.*m_pos, fp];
        un  = [X.*m_neg, fn];
        e   = d - (w0_si + wp_si*up' + wn_si*un');
        rho_p = -absrep .* fp .* wp_si(N+1:end);         % zero where x <= 0
        rho_n = -absrep .* fn .* wn_si(N+1:end);         % zero where x >  0
        ap_si = (1 - gamma_a)*ap_si + mu_a_si*e*rho_p;
        an_si = (1 - gamma_a)*an_si + mu_a_si*e*rho_n;
        w0_si = w0_si + mu_weight*e;
        wp_si = wp_si + mu_weight*e*up;
        wn_si = wn_si + mu_weight*e*un;
        e2(4, i) = e^2;

        %% History of the single / paired decay factors
        a_std_h(i)   = a_std;
        a_sp_h(:, i) = [ap_s; an_s];
    end

    mse_acc    = mse_acc    + e2 / no_of_independent_trials;
    a_std_acc  = a_std_acc  + a_std_h / no_of_independent_trials;
    a_sp_acc   = a_sp_acc   + a_sp_h  / no_of_independent_trials;
    a_i_last   = a_i_last   + a_i     / no_of_independent_trials;
    a_sip_last = a_sip_last + ap_si   / no_of_independent_trials;
    a_sin_last = a_sin_last + an_si   / no_of_independent_trials;
end

%% Smoothing (moving average of length 200)
disp('Please Wait! Smoothing Operation is Going On...')
L = 200;
h = ones(1, L)/L;
curves = zeros(nF, no_of_inputs);
for k = 1:nF
    curves(k, :) = 10*log10(filter(h, 1, mse_acc(k, :)));
end
floor_dB = 10*log10(floor_acc);

%% Figure 1: learning curves
figure;
plot(curves.', 'LineWidth', 1.1); hold on;
plot([1 no_of_inputs], floor_dB*[1 1], 'k--');
xlabel('Iterations'); ylabel('MSE (dB)'); grid on;
legend([names, {'Noise floor'}], 'Location', 'northeast');
title(sprintf('Sigmoid system, LMS (N = %d, P = %d, noise: %s)', N, P, noise_mode));

%% Figure 2: single and paired decay factors
figure;
plot(a_std_acc, 'b', 'LineWidth', 1); hold on;
plot(a_sp_acc(1, :), 'r', 'LineWidth', 1);
plot(a_sp_acc(2, :), 'm', 'LineWidth', 1);
xlabel('Iterations'); ylabel('Decay factor'); grid on;
legend('a (AEFLN)', 'a_{+} (Split AEFLN)', 'a_{-} (Split AEFLN)', 'Location', 'best');
title('Decay factors of AEFLN and Split AEFLN (mean over trials)');

%% Figure 3: final per-element decay factors
figure;
idx = 1:M_f;
plot(idx, a_i_last,   'o-', 'LineWidth', 1); hold on;
plot(idx, a_sip_last, 's-', 'LineWidth', 1);
plot(idx, a_sin_last, 'd-', 'LineWidth', 1);
xlabel('Basis function index j  (sin taps, then cos taps, per order)');
ylabel('Final decay factor'); grid on;
legend('IAEFLN a_j', 'Split IAEFLN a_{+,j}', 'Split IAEFLN a_{-,j}', 'Location', 'best');
title('Final per-element decay factors (mean over trials)');

%% Steady-state MSE over the last 1000 iterations
fprintf('\nSystem: sigmoid (Case-I), N = %d, P = %d, LMS, noise: %s\n', N, P, noise_mode);
fprintf('Noise floor = %.2f dB\n', floor_dB);
fprintf('-------------------------------------------------------------\n');
fprintf('%-14s %10s %16s %20s\n', 'Filter', 'Weights', 'Decay factors', 'MSE last 1000 (dB)');
fprintf('-------------------------------------------------------------\n');
n_w = [M_std, M_std, 2*M_part + 1, 2*M_part + 1];
n_a = [1, M_f, 2, 2*M_f];
for k = 1:nF
    fprintf('%-14s %10d %16d %20.2f\n', names{k}, n_w(k), n_a(k), ...
            10*log10(mean(mse_acc(k, end-999:end))));
end
fprintf('-------------------------------------------------------------\n');
fprintf('Final a (AEFLN) = %.3f,  a_pos = %.3f,  a_neg = %.3f (Split AEFLN)\n', ...
        a_std_acc(end), a_sp_acc(1, end), a_sp_acc(2, end));