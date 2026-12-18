#ifndef FRAMEWORK_REINFORCE_H
#define FRAMEWORK_REINFORCE_H
#include "algorithm.h"

class reinforce : public algorithm {

private:
    // FIX: the usual return at each time step, averaged over recent episodes (the "baseline").
    torch::Tensor baseline;

public:
    reinforce(std::shared_ptr<policygeneral> pol, std::shared_ptr<criticgeneral> cr, std::shared_ptr<environment> envi, double policy_learning_rate, double critic_learning_rate) : algorithm(pol, cr, envi, policy_learning_rate, critic_learning_rate)
    {
    }

    void preprocess_states(torch::Tensor states)
    {
    }

    void step()
    {
        torch::Tensor sigma2;
        torch::Tensor mu2;
        torch::Tensor logsigma2;
        states = states.index({torch::indexing::Slice(0, states.size(0) - 1, 1)}).detach();
        //std::cout<<states;
        std::tie(mu2, logsigma2) = policy->forward(states);
        sigma2 = torch::exp(logsigma2);
        // FIX: use the actions that were actually played (run_episode stored them in `actions`),
        // not new random ones: only the played actions earned these rewards.
        torch::Tensor played = actions.view({-1, 1});
        // FIX: write the log out directly, log N(a | mu, sigma) = -z^2/2 - log(sigma) - log(2 pi)/2,
        // with z = (a - mu) / sigma. log(pdf) gave -inf (and NaN) when pdf rounded to 0.
        auto log_prob2 = -0.5 * torch::pow((played - mu2) / sigma2, 2) - logsigma2 - 0.5 * std::log(2.0 * M_PI);
        //std::cout<<returns<<std::endl;

        // FIX: compare each return with the usual return at the same time step (the baseline b).
        // Raw returns say "early steps good, late steps bad" in every episode, whatever was done;
        // G - b leaves only "this episode went better (> 0) or worse (< 0) than usual here".
        // (Every pendulum episode is 200 steps, so step t lines up across episodes.)
        if (!baseline.defined())
            baseline = returns.clone();
        torch::Tensor advantage = returns - baseline;
        baseline = 0.9 * baseline + 0.1 * returns; // update the average after using it
        // FIX: minus sign. The optimizer always makes the loss SMALLER, and we want
        // sum(log_prob * G) BIGGER (actions with a high return more likely), so the loss is its negative.
        policy_loss = -torch::sum(log_prob2.squeeze(1)*advantage);

        optimizer_policy->zero_grad();
        policy_loss.backward();
        optimizer_policy->step();
    }
};
#endif // FRAMEWORK_REINFORCE_H
