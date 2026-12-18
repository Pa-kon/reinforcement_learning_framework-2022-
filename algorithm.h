#ifndef FRAMEWORK_ALGORITHM_H
#define FRAMEWORK_ALGORITHM_H
#include "critic_network.h"
#include "environment.h"
#include "pendulum.h"
#include "policy.h"
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <robot_dart/control/simple_control.hpp>
#include <robot_dart/robot_dart_simu.hpp>
#include <torch/torch.h>


class algorithm {

private:
public:
    std::shared_ptr<policygeneral> policy;
    std::shared_ptr<environment> env;
    std::shared_ptr<criticgeneral> critic;
    std::shared_ptr<torch::optim::Adam> optimizer_policy;
    std::shared_ptr<torch::optim::Adam> optimizer_critic;

    algorithm(std::shared_ptr<policygeneral> pol, std::shared_ptr<criticgeneral> cr, std::shared_ptr<environment> envi, double policy_learning_rate, double critic_learning_rate)
    {

        policy = pol;
        env = envi;
        critic = cr;
        optimizer_policy = std::make_shared<torch::optim::Adam>(policy->parameters(), /*lr=*/policy_learning_rate);
        optimizer_critic = std::make_shared<torch::optim::Adam>(critic->parameters(), /*lr=*/critic_learning_rate);
    }

    torch::Tensor returns;
    torch::Tensor curr_states;
    torch::Tensor next_states;
    torch::Tensor actions;
    torch::Tensor rewards;
    torch::Tensor dones;

    torch::Tensor policy_loss;
    torch::Tensor critic_loss;

    torch::Tensor states;
    // FIX (a setting, not a bug): gamma 0.99 instead of 0.999. A reward k steps later counts gamma^k:
    // with 0.999 even 1,000 steps later still counts 37%, but an episode is only 200 steps,
    // so every action was blamed or praised for almost everything after it.
    // With 0.99 the weight halves about every 70 steps (3.5 s): actions are judged mostly by what they cause soon.
    double gamma = 0.99;
    double sum_of_rewards;

    void run_episode()
    {
        double reward;
        bool done;
        bool success = false;
        sum_of_rewards = 0;
        torch::Tensor state = env->reset();
        // FIX: reset only once. A second reset() restarted the episode for nothing.
        states = state.unsqueeze(0).clone();
        torch::Tensor tempreward;
        int index = 0;
        std::vector<int> num_dones;
        std::vector<double> gt;
        double temp_gt=0;

        // zero these
        actions = torch::empty({0});
        rewards = torch::empty({0});
        dones = torch::empty({0});
        curr_states = torch::empty({0});
        next_states = torch::empty({0});
        returns = torch::empty({0});

        {
            torch::NoGradGuard no_grad;
            while (true) {
                // calculate probabilities of taking each action
                torch::Tensor action = policy->act(state);

                done = false;

                // use action in the environment
                std::tie(state, reward, done) = env->step(action);

                if (states.size(0) == 0)
                    states = state.unsqueeze(0);
                else
                    states = torch::cat({states, state.unsqueeze(0)}, 0);

                if (actions.size(0) == 0)
                    actions = action;
                else
                    actions = torch::cat({actions, action});

                if (rewards.size(0) == 0)
                    rewards = torch::tensor({reward}, torch::kDouble);
                else {
                    tempreward = torch::tensor({reward}, torch::kDouble);
                    rewards = torch::cat({rewards, tempreward});
                }

                // FIX: the pendulum's `done` only means "10 seconds are up", not a real end.
                // The state after it still has a future, so the mask stays 1 here.
                // (0 would be right only for a real end, where nothing can follow.)
                num_dones.push_back(1);

                if (done) {
                    // FIX: no reset here: the next run_episode() starts with one.
                    break;
                }
            }

            int numdonessize = num_dones.size();
            dones = torch::from_blob(num_dones.data(), {numdonessize}, torch::kInt32).to(torch::kDouble);
            torch::Tensor a = torch::sum(rewards);
            sum_of_rewards = a.item<double>();

            // FIX: the return of step i is what came AFTER it: G_i = r_i + gamma * G_(i+1).
            // So walk backwards from the end. The old loop summed from the START up to i,
            // which gave every step the rewards that came before its action.
            gt.resize(rewards.size(0));
            for (int i = rewards.size(0) - 1; i >= 0; i--) {
                temp_gt = rewards[i].item<double>() + gamma * temp_gt;
                gt[i] = temp_gt;
            }
            //std::cout<<gt<<std::endl;
            returns = torch::from_blob(gt.data(), {rewards.size(0)}, torch::kDouble).clone();
        }
    }

    virtual void preprocess_states(torch::Tensor states) = 0;

    virtual void step() = 0;
};
#endif