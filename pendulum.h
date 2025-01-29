#ifndef FRAMEWORK_PENDULUM_H
#define FRAMEWORK_PENDULUM_H

#include "environment.h"

/*#include "matplotlibcpp.h"
namespace plt = matplotlibcpp;*/

#ifdef GRAPHIC
#include <robot_dart/gui/magnum/graphics.hpp>
#endif

namespace rd = robot_dart;

class pendulum : public environment {

public:
    torch::Tensor _state;
    // bool done;
    // double reward;
    int simusteps = 0;
    std::shared_ptr<robot_dart::Robot> robot = std::make_shared<robot_dart::Robot>("pendulum.urdf");
    std::shared_ptr<robot_dart::RobotDARTSimu> simu = std::make_shared<robot_dart::RobotDARTSimu>(0.001);

    pendulum()
    {
        robot->fix_to_world();
        robot->set_position_enforced(true);
        robot->set_actuator_types("torque");
        simu->add_robot(robot);
#ifdef GRAPHIC
        auto graphics = std::make_shared<robot_dart::gui::magnum::Graphics>();
        simu->set_graphics(graphics);
#endif
        //_state = torch::tensor({M_PI}, torch::kDouble);

        reset();
    }

    std::tuple<torch::Tensor, double, bool> step(torch::Tensor act) override
    {
        bool success = false;
        double move = act.item<double>();

        auto cmds = rd::make_vector({move});

        for (int i = 0; i < 50; i++) {
            robot->set_commands(cmds);
            simu->step_world();
            simusteps++;
        }

        double temp_pos = robot->positions()[0];

        double sin_pos = std::sin(temp_pos);
        double cos_pos = std::cos(temp_pos);
        bool done = false;
        double reward;
        double temp_velocity = robot->velocities()[0];
        double theta = angle_dist(temp_pos, 0.);
        reward = -theta;


        // if (std::abs(M_PI-temp_pos)<0.0001) {
        if (theta < 0.2) {
            reward = 10;
        }
        if (simusteps == 10000) {

            done = true;
            simusteps = 0;
            // std::cout << "fail" << std::endl;
            success = false;
        }

        _state = torch::tensor({sin_pos, cos_pos, temp_velocity}, torch::kDouble);

        return {_state, reward, done};
    }

    torch::Tensor reset() override
    {
        simusteps = 0;
        robot->reset();
        robot->set_positions(robot_dart::make_vector({0}));
        _state = torch::tensor({sin(0),cos(0),0.0}, torch::kDouble);
        return _state;
    }

    double angle_dist(double a, double b)
    {
        double theta = b - a;
        while (theta < -M_PI)
            theta += 2 * M_PI;
        while (theta > M_PI)
            theta -= 2 * M_PI;
        return std::abs(theta);
    }
};

#endif // FRAMEWORK_PENDULUM_H
