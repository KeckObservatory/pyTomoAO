# fitting.py

"""
This module contains the fitting class for handling deformable mirror fitting operations.
It includes methods for computing influence functions, generating fitting matrices,
and fitting OPD maps.
"""

import logging

import numpy as np

from pyTomoAO._logging import resolve_logger
from pyTomoAO._plotting import pyplot

# Module logger; see the note in pyTomoAO/reconstructor.py.
logger = logging.getLogger(__name__)


class fitting:
    """
    A class for handling deformable mirror fitting operations with influence function computation.

    This class provides methods for computing influence functions, generating fitting matrices,
    and fitting optical path difference (OPD) maps for deformable mirror control. The class
    supports both single and double Gaussian influence functions, and can handle different
    grid resolutions and actuator geometries. The class forwards attribute access to dmParams
    when appropriate.

    Parameters
    ----------
    dmParams : object
        An instance of a class containing DM geometry parameters
    logger : logging.Logger, optional
        Deprecated, to be removed in 3.0. pyTomoAO logs through its module loggers; configure
        the ``pyTomoAO`` logger with the :mod:`logging` module instead. A logger passed here
        only receives the constructor's messages, and passing one emits a
        ``DeprecationWarning``.

    Returns
    -------
    None
        Initializes the fitting object with the specified parameters.

    Notes
    -----
    The class maintains several internal attributes:

    - modes : numpy.ndarray
        Array containing influence function modes
    - resolution : int
        Resolution of the grid for influence function computation
    - _fitting_matrix : numpy.ndarray
        Matrix used for fitting OPD maps to actuator commands
    - _influence_functions : numpy.ndarray
        Matrix of influence functions for each actuator
    - actuator_coordinates : list
        List of (y, x) coordinate tuples for all actuators
    """

    def __init__(self, dmParams, logger=None):
        """
        Initialize the fitting class.

        Parameters
        ----------
        dmParams : object
            An instance of a class containing DM geometry parameters
        logger : logging.Logger, optional
            Deprecated, see the class docstring.
        """
        # The deprecated argument shadows the module logger in this method only.
        logger = resolve_logger(logger, logging.getLogger(__name__), "fitting")
        logger.info("\n -->> Initializing fitting object <<--")
        self.dmParams = dmParams
        # Initialize other class attributes as needed
        self.modes = None
        self.resolution = 49  # Default resolution
        self._fitting_matrix = np.array([])
        self._influence_functions = np.array([])
        logger.info("\nAll parameters initialized successfully.")

    def __getattr__(self, name):
        """
        Forward attribute access to the dmParams class if it contains the requested attribute.

        Parameters
        ----------
        name : str
            Name of the attribute to access

        Returns
        -------
        object
            The requested attribute from dmParams

        Raises
        ------
        AttributeError
            If the attribute doesn't exist in either class
        """
        if hasattr(self.dmParams, name):
            return getattr(self.dmParams, name)
        raise AttributeError(f"Neither 'fitting' nor 'dmParams' has attribute '{name}'")

    def __setattr__(self, name, value):
        """
        Forward attribute setting to the dmParams class if it contains the specified attribute.

        Parameters
        ----------
        name : str
            Name of the attribute to set
        value : object
            Value to assign to the attribute
        """
        # Special case for initialization and our own attributes
        if name in [
            "dmParams",
            "modes",
            "resolution",
            "_fitting_matrix",
            "_influence_functions",
        ] or not hasattr(self, "dmGeometry"):
            object.__setattr__(self, name, value)
        elif hasattr(self.dmParams, name):
            setattr(self.dmParams, name, value)
        else:
            object.__setattr__(self, name, value)

    @property
    def F(self):
        """
        Get the fitting matrix.

        Returns
        -------
        numpy.ndarray
            The fitting matrix for OPD map to actuator command conversion
        """
        logger.debug("Accessing the fitting matrix property.")
        return self._fitting_matrix

    @F.setter
    def F(self, value):
        """
        Set the fitting matrix.

        Parameters
        ----------
        value : numpy.ndarray
            The fitting matrix to set

        Raises
        ------
        ValueError
            If the value is not a 2D numpy array
        """
        logger.debug("Setting the fitting matrix property.")
        if isinstance(value, np.ndarray) and value.ndim == 2:
            self._fitting_matrix = value
        else:
            logger.error("Invalid fitting matrix value. Must be a 2D numpy array.")
            raise ValueError("Fitting matrix must be a 2D numpy array.")

    @property
    def fitting_matrix(self):
        """
        Get the fitting matrix (alias for F property).

        Returns
        -------
        numpy.ndarray
            The fitting matrix for OPD map to actuator command conversion
        """
        logger.debug("Accessing the full name fitting_matrix property.")
        return self._fitting_matrix

    @fitting_matrix.setter
    def fitting_matrix(self, value):
        """
        Set the fitting matrix (alias for F property).

        Parameters
        ----------
        value : numpy.ndarray
            The fitting matrix to set
        """
        self.F = value

    @property
    def IF(self):
        """
        Get the influence functions matrix.

        Returns
        -------
        numpy.ndarray
            The influence functions matrix
        """
        logger.debug("Accessing the influence functions property.")
        return self._influence_functions

    @IF.setter
    def IF(self, value):
        """
        Set the influence functions matrix.

        Parameters
        ----------
        value : numpy.ndarray
            The influence functions matrix to set

        Raises
        ------
        ValueError
            If the value is not a 2D numpy array
        """
        logger.debug("Setting the influence functions property.")
        if isinstance(value, np.ndarray) and value.ndim == 2:
            self._influence_functions = value
        else:
            logger.error("Invalid influence functions value. Must be a 2D numpy array.")
            raise ValueError("Influence functions must be a 2D numpy array.")

    @property
    def influence_functions(self):
        """
        Get the influence functions matrix (alias for IF property).

        Returns
        -------
        numpy.ndarray
            The influence functions matrix
        """
        logger.debug("Accessing the full name influence_functions property.")
        return self._influence_functions

    @influence_functions.setter
    def influence_functions(self, value):
        """
        Set the influence functions matrix (alias for IF property).

        Parameters
        ----------
        value : numpy.ndarray
            The influence functions matrix to set
        """
        self.IF = value

    def fit(self, opd_map):
        """
        Multiply the OPD map by the fitting matrix to obtain the command vector.

        Parameters
        ----------
        opd_map : numpy.ndarray
            The Optical Path Difference (OPD) map to be fitted

        Returns
        -------
        numpy.ndarray
            The command vector to send to the DM

        Raises
        ------
        ValueError
            If the fitting matrix is not set
        """
        logger.info("\nPerforming fitting of the OPD map.")
        if self.F.size == 0:
            logger.error("Fitting matrix is not set.")
            raise ValueError("Fitting matrix is not set.")

        command_vector = np.dot(self.F, opd_map.flatten())
        logger.debug("Fitting completed. Command vector shape: %s", command_vector.shape)
        return command_vector

    def double_gaussian_influence(
        self, x, y, center_x=0, center_y=0, w1=2, w2=-1, sigma1=0.54, sigma2=0.85
    ):
        """
        Compute the double Gaussian influence function for a deformable mirror.

        This function allows placement of a double Gaussian influence function at
        any position on a grid of any dimensions.

        Parameters
        ----------
        x, y : float or numpy.ndarray
            Coordinates at which to evaluate the influence function
        center_x, center_y : float
            Center coordinates of the double Gaussian function
        w1, w2 : float
            Weights of the two Gaussian components
        sigma1, sigma2 : float
            Standard deviations of the two Gaussian components

        Returns
        -------
        float or numpy.ndarray
            Influence function value at the given coordinates
        """
        # Calculate distances from the center position
        dx = x - center_x
        dy = y - center_y

        # Compute the two Gaussian components
        gauss1 = w1 * np.exp(-(dx**2 + dy**2) / (2 * sigma1**2)) / (2 * np.pi * sigma1**2)
        gauss2 = w2 * np.exp(-(dx**2 + dy**2) / (2 * sigma2**2)) / (2 * np.pi * sigma2**2)

        return gauss1 + gauss2

    def create_influence_grid(self, grid_shape, actuator_pos, w1=2, w2=-1, sigma1=0.5, sigma2=0.85):
        """
        Create a grid of the specified shape with a double Gaussian placed at the given position.

        Parameters
        ----------
        grid_shape : tuple
            Shape of the grid (height, width)
        actuator_pos : tuple
            Position (y, x) where the center of the double Gaussian should be placed
        w1, w2 : float
            Weights of the two Gaussian components
        sigma1, sigma2 : float
            Standard deviations of the two Gaussian components

        Returns
        -------
        numpy.ndarray
            2D grid with the double Gaussian influence function
        """
        height, width = grid_shape
        y, x = np.ogrid[:height, :width]

        # Convert to float coordinates if needed
        center_y, center_x = actuator_pos

        # Calculate the influence function on the grid
        return self.double_gaussian_influence(x, y, center_x, center_y, w1, w2, sigma1, sigma2)

    def extract_actuator_coordinates(self, valid_actuator_map):
        """
        Extract the (y, x) coordinates of all actuators from the map.

        Parameters
        ----------
        valid_actuator_map : numpy.ndarray
            Binary array where 1s indicate valid actuator positions

        Returns
        -------
        list
            List of (y, x) coordinate tuples for all actuators
        """
        # Find coordinates where value is 1 (True)
        y_coords, x_coords = np.where(valid_actuator_map)

        # Return as list of coordinate tuples
        return list(zip(y_coords, x_coords, strict=True))

    def map_actuators_to_new_grid(
        self, actuator_coords, original_shape, new_shape, stretch_factor=1.03
    ):
        """
        Map actuator coordinates from original grid to a new grid size.

        Maintains relative positions and stretches beyond [-1, 1] by the stretch factor.

        Parameters
        ----------
        actuator_coords : list
            List of (y, x) coordinate tuples in the original grid
        original_shape : tuple
            Shape of the original grid (height, width)
        new_shape : tuple
            Shape of the new grid (height, width)
        stretch_factor : float, optional
            Factor to stretch the normalized coordinates (default: 1.03)

        Returns
        -------
        list
            List of (y, x) coordinate tuples in the new grid, normalized and stretched
        """
        orig_height, orig_width = original_shape
        new_height, new_width = new_shape

        # Create new coordinates list
        new_coords = []

        for y, x in actuator_coords:
            # First, convert to [0, 1] range by dividing by original dimensions
            normalized_y = y / (orig_height - 1)  # -1 to account for 0-indexing
            normalized_x = x / (orig_width - 1)

            # Then, convert from [0, 1] to [-1, 1] range
            new_y = 2 * normalized_y - 1
            new_x = 2 * normalized_x - 1

            # Apply the stretch factor to extend beyond [-1, 1]
            new_y = new_y * stretch_factor
            new_x = new_x * stretch_factor

            # Finally, scale to new dimensions if needed
            if new_shape != (-1, -1):  # Assuming (-1, -1) means "keep normalized"
                new_y = new_y * (new_height - 1) / 2 + (new_height - 1) / 2
                new_x = new_x * (new_width - 1) / 2 + (new_width - 1) / 2

            new_coords.append((new_y, new_x))

        self.actuator_coordinates = new_coords
        return new_coords

    def map_actuators_to_new_grid_old(self, actuator_coords, original_shape, new_shape):
        """
        Map actuator coordinates from original grid to a new grid size (legacy method).

        Maintains relative positions using direct scaling.

        Parameters
        ----------
        actuator_coords : list
            List of (y, x) coordinate tuples in the original grid
        original_shape : tuple
            Shape of the original grid (height, width)
        new_shape : tuple
            Shape of the new grid (height, width)

        Returns
        -------
        list
            List of (y, x) coordinate tuples in the new grid
        """
        orig_height, orig_width = original_shape
        new_height, new_width = new_shape
        # Calculate scaling factors
        y_scale = new_height / orig_height
        x_scale = new_width / orig_width
        # Apply scaling to each coordinate
        new_coords = []
        for y, x in actuator_coords:
            new_y = y * y_scale + 0.5  # int(y  y_scale)*
            new_x = x * x_scale + 0.5  # int(x  x_scale)*
            new_coords.append((new_y, new_x))

        self.actuator_coordinates = new_coords
        return new_coords

    @staticmethod
    def _registration(dmParams):
        """``(shift, rotation, magnification)`` of ``dmParams``, identity where absent.

        Parameter objects without the registration attributes (written before they existed,
        or minimal stand-ins) are treated as perfectly registered.
        """
        shift = getattr(dmParams, "dmShift", None)
        rotation = getattr(dmParams, "dmRotation", None)
        magnification = getattr(dmParams, "dmMagnification", None)
        shift = np.zeros(2) if shift is None else np.asarray(shift, dtype=float)
        rotation = 0.0 if rotation is None else float(rotation)
        magnification = 1.0 if magnification is None else magnification
        magnification = np.broadcast_to(np.asarray(magnification, dtype=float), (2,))
        return shift, rotation, magnification

    @staticmethod
    def _register(x, y, shift_x, shift_y, rotation, magnification):
        """Scale, rotate (about the origin), then shift centred coordinates ``x``, ``y``."""
        x = x * magnification[0]
        y = y * magnification[1]
        c, s = np.cos(rotation), np.sin(rotation)
        return x * c - y * s + shift_x, x * s + y * c + shift_y

    def actuator_positions(
        self, dmParams=None, resolution=None, stretch_factor=1.03, gridDiameter=None
    ):
        """
        Positions of the actuators on the fitting grid, with the DM registration applied.

        Parameters
        ----------
        dmParams : object, optional
            Deformable mirror parameters. If None, uses the associated dmParams.
        resolution : int, optional
            Side of the square grid the influence functions are sampled on, i.e. the
            reconstruction grid (``gridMask.shape[0]``). If None, uses ``self.resolution``.
        stretch_factor : float, optional
            Stretch of the square actuator grid relative to the pupil (default 1.03). Not
            used with explicit ``actuatorCoordinates``.
        gridDiameter : float, optional
            Extent in metres of the ``resolution`` grid, end point to end point
            (``lgsWfsParams.DSupport`` for the reconstruction grid). Required only when
            ``dmParams.actuatorCoordinates`` is set, to convert metres to grid pixels.

        Returns
        -------
        list of tuple
            ``(y, x)`` positions in grid pixels (row, column; fractional), one per fitted
            actuator, in the order of the command vector. Also stored as
            ``self.actuator_coordinates``.

        Raises
        ------
        ValueError
            If ``actuatorCoordinates`` is set and ``gridDiameter`` is not given.

        Notes
        -----
        The grid centre ``c = (resolution - 1) / 2`` is the pupil centre. Each nominal
        position is scaled by ``dmMagnification``, rotated counter-clockwise by
        ``dmRotation`` about the centre, then shifted by ``dmShift`` actuator pitches; see
        :class:`~pyTomoAO.dmParametersClass.dmParameters`.

        - Square grid (default): the nominal positions are those of
          :meth:`map_actuators_to_new_grid`, and the pitch is their spacing on the grid,
          ``stretch_factor * (resolution - 1) / (nSupport - 1)`` pixels. With no
          registration the positions are returned untouched, so the influence functions are
          bit-identical to those of earlier releases.
        - Explicit ``actuatorCoordinates`` [m]: the registration is applied in metres with
          the pitch ``dmPitch[0]``, then converted with ``c * (1 + 2 x / gridDiameter)``.
        """
        if dmParams is None:
            dmParams = self.dmParams
        if resolution is None:
            resolution = self.resolution

        shift, rotation, magnification = self._registration(dmParams)
        registered = bool(np.any(shift != 0) or rotation != 0 or np.any(magnification != 1))
        centre = (resolution - 1) / 2
        explicit = getattr(dmParams, "actuatorCoordinates", None)

        if explicit is None:
            # Square grid: positions on the padded actuator map, mapped to the grid.
            support = dmParams.validActuatorsSupport
            coords = self.map_actuators_to_new_grid(
                self.extract_actuator_coordinates(support),
                support.shape,
                new_shape=(resolution, resolution),
                stretch_factor=stretch_factor,
            )
            if not registered:
                return coords
            pitch_y = stretch_factor * (resolution - 1) / (support.shape[0] - 1)
            pitch_x = stretch_factor * (resolution - 1) / (support.shape[1] - 1)
            y, x = (np.array(v, dtype=float) for v in zip(*coords, strict=True))
            x, y = self._register(
                x - centre,
                y - centre,
                shift[0] * pitch_x,
                shift[1] * pitch_y,
                rotation,
                magnification,
            )
            new_coords = list(zip(y + centre, x + centre, strict=True))
        else:
            if gridDiameter is None:
                raise ValueError(
                    "gridDiameter (the extent of the fitting grid in metres, e.g. "
                    "lgsWfsParams.DSupport) is required with explicit actuatorCoordinates"
                )
            explicit = np.asarray(explicit, dtype=float)
            pitch = float(np.atleast_1d(dmParams.dmPitch)[0])
            x, y = self._register(
                explicit[0],
                explicit[1],
                shift[0] * pitch,
                shift[1] * pitch,
                rotation,
                magnification,
            )
            to_pixels = 2 * centre / gridDiameter
            new_coords = list(zip(centre + y * to_pixels, centre + x * to_pixels, strict=True))

        self.actuator_coordinates = new_coords
        return new_coords

    def set_influence_function(
        self,
        dmParams=None,
        resolution=None,
        display=False,
        w1=2,
        w2=-1,
        sigma1=0.5 * 2,
        sigma2=0.85 * 2,
        stretch_factor=1.03,
        gridDiameter=None,
    ):
        """
        Generate a deformable mirror influence function based on the provided parameters.

        This method computes the influence functions for each actuator in the DM
        and stores them in the class. The actuators are placed by
        :meth:`actuator_positions`, so the DM registration (``dmShift``, ``dmRotation``,
        ``dmMagnification``) and an explicit ``actuatorCoordinates`` layout are honoured.

        Parameters
        ----------
        dmParams : object, optional
            Contains deformable mirror parameters.
            If None, uses the associated dmParams.
        resolution : int, optional
            Resolution of the output influence function grid.
            If None, uses the class default resolution.
        display : bool, optional
            Whether to display plots of the influence functions.
        w1, w2 : float, optional
            Weights for the double Gaussian function.
        sigma1, sigma2 : float, optional
            Standard deviations for the double Gaussian function, in grid pixels.
        stretch_factor : float, optional
            Factor to stretch the normalized coordinates (default: 1.03). Square grid only.
        gridDiameter : float, optional
            Extent of the grid in metres; required with explicit ``actuatorCoordinates``.
            See :meth:`actuator_positions`.

        Returns
        -------
        numpy.ndarray
            2D array representing the influence function for each actuator.
        """
        if dmParams is None:
            dmParams = self.dmParams

        if resolution is None:
            resolution = self.resolution

        logger.info("\n-->> Computing influence function <<--")

        # Actuator positions on the grid, registration applied
        new_actuator_coords = self.actuator_positions(
            dmParams, resolution, stretch_factor=stretch_factor, gridDiameter=gridDiameter
        )
        n_actuators = len(new_actuator_coords)

        # Create modes array to store influence functions
        modes = np.zeros((resolution**2, n_actuators))

        # Loop through each actuator coordinate
        for i in range(n_actuators):
            # Compute the influence function for the current actuator
            IF = self.create_influence_grid(
                (resolution, resolution), new_actuator_coords[i], w1, w2, sigma1, sigma2
            )

            # Flatten and assign to the corresponding column in the modes array
            modes[:, i] = IF.flatten()

            if display:
                plt = pyplot()
                plt.figure(1)
                plt.clf()
                plt.imshow(IF, interpolation="nearest")
                plt.title(f"Influence Function for Actuator {i}")
                plt.colorbar()
                plt.axis("off")  # Remove the axis from the plot
                plt.show()
                plt.pause(0.01)

        # Store the modes in the class and in influence_functions
        self.modes = modes
        self.IF = modes  # Use the property setter

        logger.debug("Influence function computed.")
        logger.info("\n-->> Influence function computed <<--")
        return modes
