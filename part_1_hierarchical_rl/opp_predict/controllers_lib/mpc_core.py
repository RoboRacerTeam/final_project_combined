"""Kinematic MPC core, extracted from model_predictive_control/scripts/mpc_node.py."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cvxpy
import numpy as np
from scipy.sparse import block_diag, csc_matrix

from .mpc_utils import calc_interpolated_ref_trajectory


@dataclass
class MPCConfig:
    """Copied unchanged from mpc_node.py (mpc_config)."""
    NXK: int = 4  # length of kinematic state vector: z = [x, y, v, yaw]
    NU: int = 2  # length of input vector: u = = [steering speed, acceleration]
    TK: int = 8 # finite time horizon length kinematic

    Rk: list = field(
        default_factory=lambda: np.diag([0.01, 80.0])
    )  # input cost matrix, penalty for inputs - [accel, steering_speed]
    Rdk: list = field(
        default_factory=lambda: np.diag([0.01, 40.0])
    )  # input difference cost matrix, penalty for change of inputs - [accel, steering_speed]
    Qk: list = field(
        default_factory=lambda: np.diag([13.5, 13.5, 5.5, 13.0])
    )  # state error cost matrix, for the the next (T) prediction time steps [x, y, v, yaw]
    Qfk: list = field(
        default_factory=lambda: np.diag([13.5, 13.5, 5.5, 13.0])
    )  # final state error matrix, penalty for the final state constraints: [x, y, v, yaw]

    N_IND_SEARCH: int = 20  # Search index number
    DTK: float = 0.1  # time step [s] kinematic
    dlk: float = 0.03  # dist step [m] kinematic
    LENGTH: float = 0.58  # Length of the vehicle [m]ㅌ 
    WIDTH: float = 0.31  # Width of the vehicle [m]
    WB: float = 0.33  # Wheelbase [m]
    MIN_STEER: float = -0.4189  # maximum steering angle [rad]
    MAX_STEER: float = 0.4189  # maximum steering angle [rad]
    MAX_DSTEER: float = np.deg2rad(180.0)  # maximum steering speed [rad/s]
    MAX_SPEED: float = 6.0  # maximum speed [m/s]
    MIN_SPEED: float = 0.0  # minimum backward speed [m/s]
    MAX_ACCEL: float = 3.0  # maximum acceleration [m/ss]


@dataclass
class State:
    x: float = 0.0
    y: float = 0.0
    v: float = 0.0
    yaw: float = 0.0


class MPCCore:
    def __init__(self, waypoints_csv: str, config: MPCConfig | None = None, v_scale: float = 1.0,
                 v_cap: float | None = None):
        """waypoints csv columns: x, y, yaw, v (like waypoints/<track>/mpc.csv).
        v_scale multiplies the reference speed column (a behavior parameter)."""
        self.config = config or MPCConfig()
        self.waypoints = np.genfromtxt(waypoints_csv, delimiter=",", skip_header=1)
        self.v_scale = v_scale
        self.v_cap = v_cap          # optional upper bound on the reference speed (m/s)
        self.oa = None
        self.odelta = None
        self.prev_speed = 0.0
        self.prev_steer = 0.0
        self.mpc_prob_init()

    def reset(self):
        self.oa = self.odelta = None
        self.prev_speed = self.prev_steer = 0.0

    #     mpc_prob_init, calc_ref_trajectory, predict_motion, update_state,
    #     get_model_matrix, mpc_prob_solve, linear_mpc_control
    # Only change: block_diag / csc_matrix are imported above from scipy.sparse.
    def mpc_prob_init(self):
        """
        Create MPC quadratic optimization problem using cvxpy, solver: OSQP
        Will be solved every iteration for control.
        More MPC problem information here: https://osqp.org/docs/examples/mpc.html
        More QP example in CVXPY here: https://www.cvxpy.org/examples/basic/quadratic_program.html
        """
        # Initialize and create vectors for the optimization problem
        # Vehicle State Vector
        self.xk = cvxpy.Variable(
            (self.config.NXK, self.config.TK + 1)
        )
        # Control Input vector
        self.uk = cvxpy.Variable(
            (self.config.NU, self.config.TK)
        )
        objective = 0.0  # Objective value of the optimization problem
        constraints = []  # Create constraints array

        # Initialize reference vectors
        self.x0k = cvxpy.Parameter((self.config.NXK,))
        self.x0k.value = np.zeros((self.config.NXK,))

        # Initialize reference trajectory parameter
        self.ref_traj_k = cvxpy.Parameter((self.config.NXK, self.config.TK + 1))
        self.ref_traj_k.value = np.zeros((self.config.NXK, self.config.TK + 1))

        # Initializes block diagonal form of R = [R, R, ..., R] (NU*T, NU*T)
        R_block = block_diag(tuple([self.config.Rk] * self.config.TK))

        # Initializes block diagonal form of Rd = [Rd, ..., Rd] (NU*(T-1), NU*(T-1))
        Rd_block = block_diag(tuple([self.config.Rdk] * (self.config.TK - 1)))

        # Initializes block diagonal form of Q = [Q, Q, ..., Qf] (NX*T, NX*T)
        Q_block = [self.config.Qk] * (self.config.TK)
        Q_block.append(self.config.Qfk)
        Q_block = block_diag(tuple(Q_block))
        for Qm in (self.config.Qk, self.config.Qfk):
            assert np.allclose(Qm, np.diag(np.diag(Qm))), "Qk / Qfk must be diagonal"

        # Formulate and create the finite-horizon optimal control problem (objective function)
        # The FTOCP has the horizon of T timesteps


        # TODO: Objective part 1: Influence of the control inputs: Inputs u multiplied by the penalty R
        # R * u_t^2 + Rd <-- control  efect
        for t in range(self.config.TK):
            objective += cvxpy.quad_form(self.uk[:, t], self.config.Rk)

        # TODO: Objective part 2: Deviation of the vehicle from the reference trajectory weighted by Q, including final Timestep T weighted by Qf
        # Q * (z_t,ref - z_t)^2 <-- for tracking error
        
        # penalize trakcing error for each non final prediction step
        for t in range(self.config.TK):
            yaw_err = self.xk[3, t] - self.ref_traj_k[3, t]
            
            # 1 vector that has all 4 errors [x, y, v, yaw]
            state_err = cvxpy.hstack([
                self.xk[0, t] - self.ref_traj_k[0, t],
                self.xk[1, t] - self.ref_traj_k[1, t],
                self.xk[2, t] - self.ref_traj_k[2, t],
                yaw_err
            ])
            # sum_squares(sqrt(Q) * err) == quad_form(err, Q) for diagonal Q, but keeps the
            # problem DPP (quad_form of an expression containing a Parameter is not), so cvxpy
            # compiles it once instead of on every solve (opp_predict change, ~10x faster)
            objective += cvxpy.sum_squares(cvxpy.multiply(np.sqrt(np.diag(self.config.Qk)), state_err))

        # penalize tracking error at the final prediciton step
        yaw_err_f = self.xk[3, self.config.TK] - self.ref_traj_k[3, self.config.TK]
        state_err_f = cvxpy.hstack([
            self.xk[0, self.config.TK] - self.ref_traj_k[0, self.config.TK],
            self.xk[1, self.config.TK] - self.ref_traj_k[1, self.config.TK],
            self.xk[2, self.config.TK] - self.ref_traj_k[2, self.config.TK],
            yaw_err_f
        ])
        objective += cvxpy.sum_squares(cvxpy.multiply(np.sqrt(np.diag(self.config.Qfk)), state_err_f))

        # TODO: Objective part 3: Difference from one control input to the next control input weighted by Rd
        # Rd * (u_t+1 = u_t)^2 <-- smoothness, penalzing changes between consecutive planned control inputs
        for t in range(self.config.TK - 1):
            objective += cvxpy.quad_form(self.uk[:, t + 1] - self.uk[:, t], self.config.Rdk)

        # Constraints 1: Calculate the future vehicle behavior/states based on the vehicle dynamics model matrices
        # Evaluate vehicle Dynamics for next T timesteps
        A_block = []
        B_block = []
        C_block = []
        # init path to zeros
        path_predict = np.zeros((self.config.NXK, self.config.TK + 1))
        for t in range(self.config.TK):
            A, B, C = self.get_model_matrix(
                path_predict[2, t], path_predict[3, t], 0.0
            )
            A_block.append(A)
            B_block.append(B)
            C_block.extend(C)

        A_block = block_diag(tuple(A_block))
        B_block = block_diag(tuple(B_block))
        C_block = np.array(C_block)

        # [AA] Sparse matrix to CVX parameter for proper stuffing
        # Reference: https://github.com/cvxpy/cvxpy/issues/1159#issuecomment-718925710
        m, n = A_block.shape
        self.Annz_k = cvxpy.Parameter(A_block.nnz)
        data = np.ones(self.Annz_k.size)
        rows = A_block.row * n + A_block.col
        cols = np.arange(self.Annz_k.size)
        Indexer = csc_matrix((data, (rows, cols)), shape=(m * n, self.Annz_k.size))

        # Setting sparse matrix data
        self.Annz_k.value = A_block.data

        # Now we use this sparse version instead of the old A_ block matrix
        self.Ak_ = cvxpy.reshape(Indexer @ self.Annz_k, (m, n), order="C")

        # Same as A
        m, n = B_block.shape
        self.Bnnz_k = cvxpy.Parameter(B_block.nnz)
        data = np.ones(self.Bnnz_k.size)
        rows = B_block.row * n + B_block.col
        cols = np.arange(self.Bnnz_k.size)
        Indexer = csc_matrix((data, (rows, cols)), shape=(m * n, self.Bnnz_k.size))
        self.Bk_ = cvxpy.reshape(Indexer @ self.Bnnz_k, (m, n), order="C")
        self.Bnnz_k.value = B_block.data

        # No need for sparse matrices for C as most values are parameters
        self.Ck_ = cvxpy.Parameter(C_block.shape)
        self.Ck_.value = C_block

        # TODO: Constraint part 1:
        #       Add dynamics constraints to the optimization problem
        #       This constraint should be based on a few variables:
        #       self.xk, self.Ak_, self.Bk_, self.uk, and self.Ck_
        
        # z_t+1 = Az_t + Bu_t + C
        constraints.append(cvxpy.vec(self.xk[:, 1:]) == self.Ak_ @ cvxpy.vec(self.xk[:, :-1]) + self.Bk_ @ cvxpy.vec(self.uk) + self.Ck_)

        # TODO: Constraint part 2:
        #       Add constraints on steering, change in steering angle
        #       cannot exceed steering angle speed limit. Should be based on:
        #       self.uk, self.config.MAX_DSTEER, self.config.DTK
        
        # steering cant suddenly jump, solver has to spread this turn over multipkle steps
        constraints.append(cvxpy.abs(self.uk[1, 1:] - self.uk[1, :-1])<= self.config.MAX_DSTEER * self.config.DTK)

        # TODO: Constraint part 3:
        #       Add constraints on upper and lower bounds of states and inputs
        #       and initial state constraint, should be based on:
        #       self.xk, self.x0k, self.config.MAX_SPEED, self.config.MIN_SPEED,
        #       self.uk, self.config.MAX_ACCEL, self.config.MAX_STEER
        
        # initial state z_0 = z_curr
        constraints.append(self.xk[:, 0] == self.x0k) 

        # keep speed within min and max
        constraints.append(self.xk[2, :] <= self.config.MAX_SPEED)
        constraints.append(self.xk[2, :] >= self.config.MIN_SPEED)

        # a_min <= a <= a_max and d_min <= d <= d_max
        constraints.append(cvxpy.abs(self.uk[0, :]) <= self.config.MAX_ACCEL)
        constraints.append(self.uk[1, :] <= self.config.MAX_STEER)
        constraints.append(self.uk[1, :] >= self.config.MIN_STEER)
        

        # Create the optimization problem in CVXPY and setup the workspace
        # Optimization goal: minimize the objective function
        self.MPC_prob = cvxpy.Problem(cvxpy.Minimize(objective), constraints)

    def calc_ref_trajectory(self, state, cx, cy, cyaw, sp):
        """
        Calculate interpolated reference trajectory for T steps: [x, y, v, yaw]

        Uses proper linear interpolation between waypoints based on velocity
        propagation, rather than snapping to discrete waypoint indices.

        :param state: Current vehicle state
        :param cx: Course X-Position
        :param cy: Course y-Position
        :param cyaw: Course Heading
        :param sp: speed profile
        :return: reference trajectory ref_traj (NXK x TK+1)
        """
        return calc_interpolated_ref_trajectory(
            state.x, state.y,
            cx, cy, sp, cyaw,
            self.config.DTK,
            self.config.TK
        )

    def predict_motion(self, x0, oa, od, xref):
        path_predict = xref * 0.0
        for i, _ in enumerate(x0):
            path_predict[i, 0] = x0[i]

        state = State(x=x0[0], y=x0[1], yaw=x0[3], v=x0[2])
        for (ai, di, i) in zip(oa, od, range(1, self.config.TK + 1)):
            state = self.update_state(state, ai, di)
            path_predict[0, i] = state.x
            path_predict[1, i] = state.y
            path_predict[2, i] = state.v
            path_predict[3, i] = state.yaw

        return path_predict

    def update_state(self, state, a, delta):

        # input check
        if delta >= self.config.MAX_STEER:
            delta = self.config.MAX_STEER
        elif delta <= -self.config.MAX_STEER:
            delta = -self.config.MAX_STEER

        state.x = state.x + state.v * math.cos(state.yaw) * self.config.DTK
        state.y = state.y + state.v * math.sin(state.yaw) * self.config.DTK
        state.yaw = (
            state.yaw + (state.v / self.config.WB) * math.tan(delta) * self.config.DTK
        )
        state.v = state.v + a * self.config.DTK

        if state.v > self.config.MAX_SPEED:
            state.v = self.config.MAX_SPEED
        elif state.v < self.config.MIN_SPEED:
            state.v = self.config.MIN_SPEED

        return state

    def get_model_matrix(self, v, phi, delta):
        """
        Calc linear and discrete time dynamic model-> Explicit discrete time-invariant
        Linear System: Xdot = Ax +Bu + C
        State vector: x=[x, y, v, yaw]
        :param v: speed
        :param phi: heading angle of the vehicle
        :param delta: steering angle: delta_bar
        :return: A, B, C
        """

        # State (or system) matrix A, 4x4
        A = np.zeros((self.config.NXK, self.config.NXK))
        A[0, 0] = 1.0
        A[1, 1] = 1.0
        A[2, 2] = 1.0
        A[3, 3] = 1.0
        A[0, 2] = self.config.DTK * math.cos(phi)
        A[0, 3] = -self.config.DTK * v * math.sin(phi)
        A[1, 2] = self.config.DTK * math.sin(phi)
        A[1, 3] = self.config.DTK * v * math.cos(phi)
        A[3, 2] = self.config.DTK * math.tan(delta) / self.config.WB

        # Input Matrix B; 4x2
        B = np.zeros((self.config.NXK, self.config.NU))
        B[2, 0] = self.config.DTK
        B[3, 1] = self.config.DTK * v / (self.config.WB * math.cos(delta) ** 2)

        C = np.zeros(self.config.NXK)
        C[0] = self.config.DTK * v * math.sin(phi) * phi
        C[1] = -self.config.DTK * v * math.cos(phi) * phi
        C[3] = -self.config.DTK * v * delta / (self.config.WB * math.cos(delta) ** 2)

        #make sure not zero
        A[np.abs(A) < 1e-12] = 1e-12
        B[np.abs(B) < 1e-12] = 1e-12

        return A, B, C

    def mpc_prob_solve(self, ref_traj, path_predict, x0):
        self.x0k.value = x0

        A_block = []
        B_block = []
        C_block = []
        for t in range(self.config.TK):
            A, B, C = self.get_model_matrix(
                path_predict[2, t], path_predict[3, t], 0.0
            )
            A_block.append(A)
            B_block.append(B)
            C_block.extend(C)

        A_block = block_diag(tuple(A_block))
        B_block = block_diag(tuple(B_block))
        C_block = np.array(C_block)

        self.Annz_k.value = A_block.data
        self.Bnnz_k.value = B_block.data
        self.Ck_.value = C_block

        self.ref_traj_k.value = ref_traj

        # Solve the optimization problem in CVXPY
        # Solver selections: cvxpy.OSQP; cvxpy.GUROBI
        self.MPC_prob.solve(solver=cvxpy.OSQP, verbose=False, warm_start=True)

        if (
            self.MPC_prob.status == cvxpy.OPTIMAL
            or self.MPC_prob.status == cvxpy.OPTIMAL_INACCURATE
        ):
            ox = np.array(self.xk.value[0, :]).flatten()
            oy = np.array(self.xk.value[1, :]).flatten()
            ov = np.array(self.xk.value[2, :]).flatten()
            oyaw = np.array(self.xk.value[3, :]).flatten()
            oa = np.array(self.uk.value[0, :]).flatten()
            odelta = np.array(self.uk.value[1, :]).flatten()

        else:
            print("Error: Cannot solve mpc..")
            oa, odelta, ox, oy, oyaw, ov = None, None, None, None, None, None

        return oa, odelta, ox, oy, oyaw, ov

    def linear_mpc_control(self, ref_path, x0, oa, od):
        """
        MPC contorl with updating operational point iteraitvely
        :param ref_path: reference trajectory in T steps
        :param x0: initial state vector
        :param oa: acceleration of T steps of last time
        :param od: delta of T steps of last time
        """

        if oa is None or od is None:
            oa = [0.0] * self.config.TK
            od = [0.0] * self.config.TK

        # Call the Motion Prediction function: Predict the vehicle motion for x-steps
        path_predict = self.predict_motion(x0, oa, od, ref_path)
        poa, pod = oa[:], od[:]

        # Run the MPC optimization: Create and solve the optimization problem
        mpc_a, mpc_delta, mpc_x, mpc_y, mpc_yaw, mpc_v = self.mpc_prob_solve(
            ref_path, path_predict, x0
        )

        return mpc_a, mpc_delta, mpc_x, mpc_y, mpc_yaw, mpc_v, path_predict

    def compute(self, x: float, y: float, yaw: float, v: float, warm_start: bool = True,
                v_scale: float | None = None, v_cap: float | None = None):
        """Body of odom_callback (lines ~145-208) without ROS.

        - reference speed = waypoints[:, 3] * (v_scale or self.v_scale)
        - warm_start=False: ignore and do not store self.oa / self.odelta (particle use)
        - if the solve fails, fall back to the previous command (as the node does); with
          warm_start=False fall back to (0.0 steer, current v)
        Returns: steer, speed, plan
            plan = (4, TK+1) predicted [x, y, v, yaw] from the solver (None if it failed)
        """
        cfg = self.config
        vs = self.v_scale if v_scale is None else v_scale
        vc = self.v_cap if v_cap is None else v_cap
        wp = self.waypoints
        v_ref = wp[:, 3] * vs
        if vc is not None and vc > 0:
            v_ref = np.minimum(v_ref, vc)
        ref_path = self.calc_ref_trajectory(State(x=x, y=y, v=v, yaw=yaw), wp[:, 0], wp[:, 1], wp[:, 2], v_ref)
        ref_path[3, :] = np.unwrap(ref_path[3, :])
        yaw_for_mpc = ref_path[3, 0] + ((yaw - ref_path[3, 0] + np.pi) % (2 * np.pi) - np.pi)
        x0 = [x, y, v, yaw_for_mpc]
        oa, od = (self.oa, self.odelta) if warm_start else (None, None)
        oa, od, ox, oy, oyaw, ov, _ = self.linear_mpc_control(ref_path, x0, oa, od)
        if warm_start:
            self.oa, self.odelta = oa, od
        if od is not None and oa is not None:
            steer, speed = float(od[0]), float(v + oa[0] * cfg.DTK)
            plan = np.vstack([ox, oy, ov, oyaw])
        else:
            steer, speed = (self.prev_steer, self.prev_speed) if warm_start else (0.0, v)
            plan = None
        steer = max(min(steer, cfg.MAX_STEER), cfg.MIN_STEER)
        speed = max(min(speed, cfg.MAX_SPEED), cfg.MIN_SPEED)
        if warm_start:
            self.prev_steer, self.prev_speed = steer, speed
        return steer, speed, plan
