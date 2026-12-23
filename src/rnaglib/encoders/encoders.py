"""Functions to build feature map for each feature type."""

import numpy as np
import torch

_MISSING = object()


class OneHotEncoder:
    def __init__(self, mapping, num_values=None):
        """To one-hot encode this feature.

        :param mapping: This is a dictionnary that gives an index for each possible value.
        :param num_values: If the mapping can be many to one, you should specifiy it here.
        """
        self.mapping = mapping
        self.reverse_mapping = {value: key for key, value in mapping.items()}
        if num_values is None:
            num_values = max(mapping.values())
            if 0 in mapping.values():
                num_values += 1
        self.num_values = num_values

    def add_value(self, value, x):
        """Useful for the multi-class case."""
        try:
            ind = self.mapping[value]
            x[ind] = 1.0
        except KeyError:
            pass
        return x

    def encode(self, value):
        """Assign encoding of `value` according to known possible values.

        :param value: The value to encode. If missing a default vector of full zeroes is produced.
        """
        x = self.encode_default()
        return self.add_value(value, x)

    def encode_default(self):
        x = torch.zeros(self.num_values)
        return x

    @property
    def encoding_dim(self):
        return self.num_values

    def encode_nodes(self, nodes_data, feature, out=None):
        """Batch-encode ``feature`` across ``nodes_data`` into a float32 buffer."""
        return_tensor = out is None
        if return_tensor:
            out = np.zeros((len(nodes_data), self.num_values), dtype=np.float32)
        mapping = self.mapping
        for idx, (_, attrs) in enumerate(nodes_data):
            val = attrs.get(feature, _MISSING)
            if val is not _MISSING:
                ind = mapping.get(val)
                if ind is not None:
                    out[idx, ind] = 1.0
        return torch.from_numpy(out) if return_tensor else out

    def decode(self, one_hot):
        try:
            decoded = self.reverse_mapping[torch.where(one_hot)[0].item()]
            return decoded
        except KeyError:
            return None


class MultiLabelOneHotEncoder(OneHotEncoder):
    # Returns a 2D (1, num_values) tensor per node, so opt out of 1D buffer batching.
    encode_nodes = None

    def __init__(self, mapping, num_values=None):
        super(MultiLabelOneHotEncoder, self).__init__(mapping, num_values)

    def encode(self, values):
        x = self.encode_default()
        for value in values:
            self.add_value(value, x)
        return x[None, ...]

    def decode(self, one_hot):
        decoded = []
        for non_zero in torch.where(one_hot)[0].tolist():
            decoded.append(self.reverse_mapping[non_zero])
        return decoded


class IntMappingEncoder:
    def __init__(self, mapping, default_value=0):
        """To encode this feature as an int.

        :param mapping: This is a dictionnary that gives an index for each possible value.
        :param num_values: If the mapping can be many to one, you should specifiy it here.
        """
        self.mapping = mapping
        self.reverse_mapping = {value: key for key, value in mapping.items()}
        self.default_value = default_value

    def encode(self, value):
        """Assign encoding of `value` according to known possible values.

        :param value: The value to encode. If missing, a default vector of full zeroes is produced.
        """
        try:
            return torch.tensor(self.mapping[value], dtype=torch.long)
        except KeyError:
            return self.encode_default()

    def encode_default(self):
        return torch.tensor([self.default_value], dtype=torch.long)

    def decode(self, value):
        try:
            value = value.item() if isinstance(value, torch.Tensor) else int(value)
            decoded = self.reverse_mapping[value]
            return decoded
        except KeyError:
            return None


class IntEncoder:
    def __init__(self, mapping, default_value=0):
        """Utility class to encode floats

        :param default_value: The value to return in case of failure
        """
        self.default_value = default_value
        self.mapping = mapping
        if self.mapping is not None:
            self.reverse_mapping = {v: k for k, v in typing.cast(dict, self.mapping).items()}

    def encode(self, value):
        """Assign encoding of `value` according to known possible values.

        :param value: The value to encode. If missing a default value (by default zero) is produced.
        """
        try:
            return torch.tensor([value], dtype=torch.int)
        except Exception:
            return self.encode_default()

    def encode_default(self):
        return torch.tensor([self.default_value], dtype=torch.int)

        try:
            val = value.item() if hasattr(value, "item") else int(value)
            return self.reverse_mapping[val] if self.mapping else val
        except Exception:
            return None


class FloatEncoder:
    encoding_dim = 1

    def __init__(self, default_value=0):
        """Utility class to encode floats

        :param default_value: The value to return in case of failure
        """
        self.default_value = default_value

    def encode(self, value):
        """Assign encoding of `value` according to known possible values.

        :param value: The value to encode. If missing a default value (by default zero) is produced.
        """
        try:
            return torch.tensor([value], dtype=torch.float)
        except Exception:
            return self.encode_default()

    def encode_default(self):
        return torch.tensor([self.default_value], dtype=torch.float)

    def encode_nodes(self, nodes_data, feature, out=None):
        """Batch-encode ``feature`` across ``nodes_data`` into a float32 buffer."""
        return_tensor = out is None
        if return_tensor:
            out = np.zeros((len(nodes_data), 1), dtype=np.float32)
        default_f = float(self.default_value)
        col = out[:, 0]
        if default_f != 0.0:
            col[:] = default_f
        for idx, (_, attrs) in enumerate(nodes_data):
            val = attrs.get(feature, _MISSING)
            if val is _MISSING or val is None:
                continue
            if isinstance(val, (int, float, np.number)):
                col[idx] = float(val)
            elif not isinstance(val, str):
                try:
                    col[idx] = float(val)
                except (ValueError, TypeError):
                    col[idx] = default_f
        return torch.from_numpy(out) if return_tensor else out

    def decode(self, value):
        return value.item()


class BoolEncoder:
    encoding_dim = 1

    def __init__(self, default_value=False):
        """To encode bools. A possible encoding is to have no value in which case it defaults to False.

        :param default_value: To switch the default behavior. This is not recommended because not aligned with the data
        """
        self.default_value = default_value

    @staticmethod
    def _to_bool(value) -> bool:
        """Convert arbitrary non-None feature values to bool (non-zero / truthy -> True)."""
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return value != 0
        if isinstance(value, (dict, list, tuple, set)):
            # Containers cannot be cast to float; treat as True without raising
            return True
        try:
            # Handles str, NumPy scalars (np.bool_, np.int64, np.float32), and 0-d torch.Tensor
            return float(value) != 0
        except (ValueError, TypeError):
            return True

    def encode(self, value):
        """Assign encoding of `value` according to known possible values.

        :param value: The value to encode. If missing the default value (False by default) is produced.
        """
        if value is None:
            return self.encode_default()
        return torch.tensor([self._to_bool(value)], dtype=torch.float)

    def encode_default(self):
        x = torch.tensor([self.default_value], dtype=torch.float)
        return x

    def encode_nodes(self, nodes_data, feature, out=None):
        """Batch-encode ``feature`` across ``nodes_data`` into a float32 buffer."""
        return_tensor = out is None
        if return_tensor:
            out = np.zeros((len(nodes_data), 1), dtype=np.float32)
        default_f = 1.0 if self.default_value else 0.0
        col = out[:, 0]
        if default_f != 0.0:
            col[:] = default_f
        to_bool = self._to_bool
        for idx, (_, attrs) in enumerate(nodes_data):
            val = attrs.get(feature, _MISSING)
            if val is _MISSING or val is None:
                continue
            col[idx] = 1.0 if to_bool(val) else 0.0
        return torch.from_numpy(out) if return_tensor else out

    def decode(self, value):
        return value.item()


class ListEncoder:
    def __init__(self, list_length):
        """To encode lists, cast them as tensor if possible, otherwise just return zeroes.

        :param list_length: We need the lists to be fixed length
        """
        self.list_length = list_length
        size = [list_length]
        self.default_value = torch.zeros(size=size, dtype=torch.float)

    @property
    def encoding_dim(self):
        return self.default_value.shape[0]

    def encode(self, value):
        """Assign encoding of `value` according to known possible values.

        :param value: The value to encode. If missing the default value (A list of zeros) is produced.
        """
        if value is None or (isinstance(value, (list, tuple)) and None in value):
            return self.encode_default()
        try:
            x = torch.tensor(value, dtype=torch.float)
        except Exception:
            return self.encode_default()
        return x

    def encode_default(self):
        return self.default_value.clone()

    def encode_nodes(self, nodes_data, feature, out=None):
        """Batch-encode ``feature`` across ``nodes_data`` into a float32 buffer."""
        width = self.encoding_dim
        return_tensor = out is None
        if return_tensor:
            out = np.zeros((len(nodes_data), width), dtype=np.float32)
        for idx, (_, attrs) in enumerate(nodes_data):
            val = attrs.get(feature, _MISSING)
            if val is _MISSING or val is None:
                continue
            if (isinstance(val, (list, tuple)) and None in val) or (
                isinstance(val, np.ndarray) and val.dtype == object and any(v is None for v in val)
            ):
                continue
            try:
                if len(val) == width:
                    out[idx] = val
            except (ValueError, TypeError):
                pass
        return torch.from_numpy(out) if return_tensor else out

    def decode(self, value):
        return value.item()


class NucleotideEncoder:
    def __init__(self):
        """Fixed encoder for ACGU nucleotides.
        Maps: A->1, C->2, G->3, U->4, everything else->0
        """
        self.mapping = {"A": 1, "C": 2, "G": 3, "U": 4}
        self.reverse_mapping = {1: "A", 2: "C", 3: "G", 4: "U", 0: "X"}
        self.num_classes = 5  # Including the default class

    def encode(self, value):
        """Convert nucleotide to its integer label.
        Returns 0 for any non-ACGU input.

        :param value: The nucleotide to encode
        :return: Tensor containing the integer label
        """
        try:
            value = value.upper()
            label = self.mapping.get(value, 0)
            return torch.tensor([label], dtype=torch.long)
        except (AttributeError, TypeError):
            return torch.tensor([0], dtype=torch.long)

    def decode(self, value):
        """Convert the integer label back to nucleotide
        Returns 'X' for 0 (unknown/non-standard nucleotide)

        :param value: Integer tensor to decode
        :return: Corresponding nucleotide or 'X' for non-standard
        """
        try:
            int_value = value.item()
            return self.reverse_mapping.get(int_value, "X")
        except (AttributeError, TypeError):
            return "X"


# Interesting Counters :
# To get those, run 'get_all_labels with the counter option. This is useful to produce the
# one hot encoding (by discarding the really scarce ones)
# node dbn :
# {'(': 1595273, '.': 2694367, ')': 1596160, '[': 52080, ']': 51598, '{': 9862, '}': 9916, '>': 2076, '<': 2078,
# 'A': 529, 'a': 524, 'B': 30, 'b': 29, 'O': 1, 'P': 1, 'C': 1, 'Q': 1, 'D': 1, 'E': 1, 'R': 1, 'F': 1, 'G': 1,
# 'S': 1, 'H': 1, 'I': 1, 'T': 1, 'J': 1, 'K': 1, 'U': 1, 'L': 1, 'M': 1, 'V': 1, 'N': 1}
# Node puckering :
# {"C3'-endo": 4899464, "C4'-exo": 109199, "C2'-exo": 182706, "C3'-exo": 38963, "O4'-endo": 18993, "O4'-exo": 1143,
#  "C4'-endo": 2825, "C2'-endo": 720607, "C1'-exo": 36287, "C1'-endo": 4277, '': 78}

# Then to produce a default one hot, use : {k: v for v, k in enumerate(dict_to_one_hot)}
