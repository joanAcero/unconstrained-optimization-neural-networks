%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Nadine Jager, Joan Acero
%
% UOSOL_ST Unconstrained optimization solver for training
%   Solves a minimization problem using one of three methods:
%   1: Gradient Method (GM) with line search
%   3: BFGS (Quasi-Newton) with line search
%   7: Stochastic Gradient Method (SGM) with decaying learning rate
%
%   Usage:
%    [wo, Lo, niter] = uosol_st(L, gL, Xtr, ytr, w0, par)
%
%   Inputs:
%    L     - Function handle for the Loss function.
%            Must have the signature L(w, X, y).
%    gL    - Function handle for the Gradient of the loss function.
%            Must have the signature gL(w, X, y).
%    Xtr   - Training input data (e.g., d x p matrix).
%    ytr   - Training label data (e.g., 1 x p matrix).
%    Xte   - Test input data 
%    yte   - Test label data 
%    w0    - Initial weights vector (e.g., d*h + h + h*c + c).
%    par   - Struct containing all hyperparameters for the solver.
%
%   Parameter Struct 'par':
%    par.isd - Solver ID: 1 (GM), 3 (BFGS), 7 (SGM).
%
%    --- Parameters for GM (isd=1) and BFGS (isd=3) ---
%    par.epsG     - Gradient norm tolerance for convergence.
%    par.maxiter  - Maximum number of iterations.
%    par.almax    - Initial/maximum step length for line search.
%    par.almin    - Minimum step length for dynamic alpha update.
%    par.c1       - Wolfe condition parameter (Armijo).
%    par.c2       - Wolfe condition parameter (Curvature).
%
%    --- Parameters for SGM (isd=7) ---
%    par.sg.emax    - Maximum number of epochs.
%    par.sg.eworse  - Patience (epochs) for early stopping.
%    par.sg.m       - Minibatch size.
%    par.sg.al0     - Initial learning rate (alpha_0^SG).
%    par.sg.be      - Fraction of steps for LR decay (beta^SG).
%    par.sg.seed    - Base random seed for epoch shuffling.
%
%   Returns:
%    wo    - Optimal weights found.
%            (For GM/BFGS, this is the final weight vector.
%             For SGM, this is the 'w_best' corresponding to 'Lo'.)
%    Lo    - Optimal loss value corresponding to wo.
%            (For SGM, this is the 'L_best' found on the full dataset.)
%    niter - Number of iterations performed.
%            (For GM/BFGS, this is optimization iterations.
%             For SGM, this is total *minibatch steps*.)
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%


function [wo, Lo, niter] = uosol(L, gL, Xtr, ytr, w0, par, Xte, yte)
w = w0;
niter = 0;

% Set empty test set if not provided (only required by SGM)
if nargin < 8
    Xte = []; 
    yte = [];
end
switch par.isd

    %%%%%%%%%%%%%%%%%%%%%%%%%%%
    % CASE 1: Gradient Method %
    %%%%%%%%%%%%%%%%%%%%%%%%%%%
    case 1 
        f_prev = L(w, Xtr, ytr);
        Lo_prev_log = f_prev; 
        e_prev = 1; 
        while norm(gL(w, Xtr, ytr)) > par.epsG && niter < par.maxiter
            % 1) Compute the step direction
            gk = gL(w,Xtr, ytr); 
            dk = -gk; 
            % 2) Comupte the step length
            %    At the first iteration, use predefined alpha max.
            if niter == 0
                alpha_max = par.almax; 
            %    Other iterations update alphamax dynamically (N&W pg 58)
            else
                f_curr = L(w, Xtr, ytr);
                alpha_max = 2*(f_curr - f_prev)/(gk'*dk);
                f_prev = f_curr;
            end
            [alpha, iout] = uoBLSNW32(@(w) L(w, Xtr, ytr), @(w) gL(w, Xtr, ytr), w, dk, alpha_max, par.c1, par.c2);
            % 3) Update weights
            w = w + alpha*dk;
            niter = niter + 1;

            if par.log && (mod(niter, 10) == 0 || niter == 1 || niter == par.maxiter)
                Lo = L(w, Xtr, ytr);
                e_curr = abs(Lo - Lo_prev_log);
                r = NaN; % Default to NaN
                if e_prev > 1e-12 && niter > 1 % Avoid division by zero and calculate after 1st iter
                    r = e_curr / e_prev;
                end
                fprintf('[GM] Iter %5d | Train Loss = %.6e | Rate (r) = %.4f\n', niter, Lo, r);
                Lo_prev_log = Lo;
                e_prev = e_curr;
            end
        end

    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % CASE 3: BFGS (Quasi-Newton Method) %
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    case 3
        % Initialize the first hessian as the identity matrix
        H = eye(length(w0));
        f_prev = L(w, Xtr, ytr);
        Lo_prev_log = f_prev;
        e_prev = 1;
        % Loop until stopping criteria
        while norm(gL(w, Xtr, ytr)) > par.epsG && niter < par.maxiter
            % 1) Compute the step direction
            gk = gL(w, Xtr, ytr);
            dk = -H*gk;

            % 2) Compute the step length
            %   At the first iteration, use predefined alpha max.
            if niter == 0
                alpha_max = par.almax; 
            %   Other iterations update alphamax dynamically (N&W pg 58)
            else
                f_curr = L(w, Xtr, ytr);
                alpha_max = 2*(f_curr - f_prev)/(gk'*dk);
                f_prev = f_curr;
            end
            [alpha, iout] = uoBLSNW32(@(w) L(w, Xtr, ytr), @(w) gL(w, Xtr, ytr), w, dk, alpha_max, par.c1, par.c2);
            % 3) Update weights
            w_new = w + alpha*dk;
            % 4) Update the approximation to the Hessian
            s = w_new - w;
            y = gL(w_new, Xtr, ytr) - gk;
            rho = 1/(y'*s);
            H = (eye(length(w_new))-rho*s*y')*H*(eye(length(w_new))-rho*y*s') + rho*s*s';

            w = w_new;
            niter = niter + 1;
            % Monitor loss if logging is enabled
            if par.log && (mod(niter, 10) == 0 || niter == 1 || niter == par.maxiter)
                Lo = L(w, Xtr, ytr);
                e_curr = abs(Lo - Lo_prev_log);
                r = NaN; % Default to NaN
                if e_prev > 1e-12 && niter > 1 % Avoid division by zero and calculate after 1st iter
                    r = e_curr / e_prev;
                end
                fprintf('[BFGS] Iter %5d | Train Loss = %.6e | Rate (r) = %.4f\n', niter, Lo, r);
                Lo_prev_log = Lo;
                e_prev = e_curr;
            end
        end
   
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % CASE 3: Stochastic Gradient Method %
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    case 7

        if isempty(Xte) || isempty(yte)
            error('SGM (isd=7) requires 8 arguments, including Xte and yte, for early stopping.');
        end
        % Set the SGM parameters
        e_max = par.sg.emax;
        e_worse = par.sg.eworse;
        alpha0_SG = par.sg.al0;
        beta_SG = par.sg.be;
        
        p = size(Xtr,2);
        m = par.sg.m;
        
        k_steps_per_epoch = ceil(p/m); % Step 'k' at which LR stops decaying
        alpha_SG = 0.01 * alpha0_SG;
        
        k_max_SG = k_steps_per_epoch * e_max; 
        kSG_stop = round(beta_SG * k_max_SG);
        % Initialize counters and best-so-far trackers
        e = 0;
        s = 0;
        L_best = inf;
        w_best = w;
        
        if par.log == 1
            fprintf('\n[SGM Training Log]\n');
            fprintf('Epoch\tTrain Loss\tTest Loss\tBest Test Loss\tPatience Counter\n');
            fprintf('-------------------------------------------------------------\n');
        end

        % Outer loop (Epochs) with early stopping
        while e < e_max && s < e_worse
            % Shuffle dataset indices for the new epoch
            rng(par.sg.seed + e);
            P = randperm(p);
            % Inner loop (Minibatches)
            for i = 0:(k_steps_per_epoch-1)
                niter = niter + 1;
                % 1) Get the current minibatch
                idx = P(i*m+1:min((i+1)*m,p));
                Xs  = Xtr(:, idx);
                ys  = ytr(:, idx);
                % 2) Compute stochastic gradient and direction
                gk = gL(w, Xs, ys);
                dk = -gk;
                % 3) Calculate decaying learning rate (alpha^k)
                if niter <= kSG_stop
                    alpha = (1 - niter/kSG_stop)*alpha0_SG + (niter/kSG_stop)*alpha_SG;
                else
                    alpha = alpha_SG;
                end
                % 4) Update weights
                w = w + alpha*dk;
            end
            % --- End of inner loop ---
            e = e + 1;
            % 5) Evaluate on full TEST dataset and check early stopping
            L_curr = L(w, Xte, yte);
            
            if L_curr < L_best
                % New best model found
                L_best = L_curr;
                w_best = w;
                s = 0;
            else
                % No improvement
                s = s + 1;
            end

            if par.log && (mod(e, 5) == 0 || e == 1 || e == e_max || s == e_worse)
                L_train = L(w, Xtr, ytr);
                fprintf('%5d\t%.4e\t%.4e\t%.4e\t%d\n', e, L_train, L_curr, L_best, s);
            end

                        
    end
    % --- End of outer loop ---
    % Return the best model found
    wo = w_best; 
    Lo = L_best;
end
if par.isd == 1 || par.isd == 3
    wo = w;
    Lo = L(wo, Xtr, ytr);
end
