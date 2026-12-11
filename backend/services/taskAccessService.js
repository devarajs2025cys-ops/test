import { normalizeUserRole } from '../models/User.js';

export function escapeRegex(value) {
  return String(value).replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

export function sameId(a, b) {
  return Boolean(a && b && String(a) === String(b));
}

export function buildAssigneeFilters(user) {
  const filters = [{ assignedTo: user._id }];
  if (user.fullName) {
    filters.push({
      assignedTo: null,
      assignedEmployee: new RegExp(`^${escapeRegex(user.fullName.trim())}$`, 'i'),
    });
  }
  return filters;
}

export function matchesAssignee(task, user) {
  if (task.assignedTo) {
    return sameId(task.assignedTo, user?._id);
  }
  return Boolean(
    user?.fullName &&
      task.assignedEmployee &&
      task.assignedEmployee.trim().toLowerCase() === user.fullName.trim().toLowerCase()
  );
}

/**
 * Checks whether a user is allowed to view or interact with a task based on role and assignment.
 */
export function isTaskPermittedForUser(task, user) {
  const role = normalizeUserRole(user?.role);
  if (role === 'Admin') return true;

  if (role === 'Manager') {
    return (
      matchesAssignee(task, user) ||
      sameId(task.createdBy, user?._id) ||
      sameId(task.managerId, user?._id)
    );
  }

  if (role === 'Employee') {
    return matchesAssignee(task, user);
  }

  return false;
}

/**
 * Builds the MongoDB base query filter for tasks accessible to the given user.
 */
export function buildTaskAccessFilter(user) {
  const role = normalizeUserRole(user?.role);

  if (role === 'Admin') {
    return {};
  }
  if (role === 'Manager') {
    return {
      $or: [
        ...buildAssigneeFilters(user),
        { createdBy: user._id },
        { managerId: user._id },
      ],
    };
  }
  if (role === 'Employee') {
    return { $or: buildAssigneeFilters(user) };
  }

  return null;
}
