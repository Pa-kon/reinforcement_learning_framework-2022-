#ifndef FRAMEWORK_ACTOR_CRITIC_H
#define FRAMEWORK_ACTOR_CRITIC_H
#include "algorithm.h"

class ac : public algorithm {
public:
private:

public:
    ac(std::shared_ptr<policygeneral> pol, std::shared_ptr<criticgeneral> cr, std::shared_ptr<environment> envi, double policy_learning_rate, double critic_learning_rate) : algorithm(pol, cr, envi, policy_learning_rate, critic_learning_rate)
    {
    }

    void preprocess_states(torch::Tensor states)
    {
        curr_states = states.index({torch::indexing::Slice(0, states.size(0) - 1, 1)}).detach();
        next_states = states.index({torch::indexing::Slice(1, states.size(0), 1)}).detach();
    }

    void step()
    {
        torch::Tensor sigma1;
        torch::Tensor mu1;
        torch::Tensor logsigma1;
        std::tie(mu1, logsigma1) = policy->forward(curr_states);
        sigma1 = torch::exp(logsigma1);
        // FIX: log-probability of the actions that were actually played, written out directly
        // (same fix as in reinforce.h).
        torch::Tensor played = actions.view({-1, 1});
        auto log_prob = -0.5 * torch::pow((played - mu1) / sigma1, 2) - logsigma1 - 0.5 * std::log(2.0 * M_PI);

        torch::Tensor current_values = critic->forward(curr_states, actions);
        torch::Tensor q_target;
        {
            torch::NoGradGuard no_grad;

            torch::Tensor mu2;
            torch::Tensor logsigma2;
            std::tie(mu2, logsigma2) = policy->forward(next_states);
            torch::Tensor sigma2 = torch::exp(logsigma2);

            auto sampler2 = torch::randn({next_states.size(0), 1}) * sigma2 + mu2;
            torch::Tensor next_actions = sampler2.detach(); // to(torch::kDouble)
            next_actions = torch::squeeze(next_actions, 1);

            torch::Tensor next_values = critic->forward(next_states, next_actions);

            // FIX: the target is r + gamma * Q(s', a'), without "- current_values".
            // With the minus, Q learned (r + gamma Q') / 2: it only looked about 2 steps ahead.
            q_target = rewards.detach().view({-1, 1}) + dones.view({-1, 1}) * gamma * next_values;
        }
        policy_loss = -torch::mean((current_values.detach()).squeeze(1) * log_prob.squeeze(1));
        optimizer_policy->zero_grad();
        policy_loss.backward();
        torch::nn::utils::clip_grad_value_(policy->parameters(), 5);
        optimizer_policy->step();

        // FIX: 10 critic updates per episode instead of 1. The actor is steered by the critic's
        // values, and one small step per episode was far too slow for the critic to learn them.
        // (The target q_target stays the same; only the critic's guess moves towards it.)
        for (int k = 0; k < 10; k++) {
            current_values = critic->forward(curr_states, actions);
            critic_loss = torch::nn::functional::mse_loss(current_values.squeeze(1), q_target.squeeze(1).detach(), torch::kMean);
            optimizer_critic->zero_grad();
            critic_loss.backward();
            optimizer_critic->step();
        }
    }
};
#endif // FRAMEWORK_ACTOR_CRITIC_H
